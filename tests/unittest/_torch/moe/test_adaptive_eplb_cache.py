# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB calibration cache: its key and its eviction."""

import errno
import fcntl
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pynvml
import pytest
import torch
from _torch.moe.test_adaptive_eplb_balancer import _calibration

import tensorrt_llm
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import calibrate
from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig

pytestmark = pytest.mark.cpu_only

IDENTITY = dict(device="GPU", ep_size=4, tactics={"8": "a"})


@pytest.fixture
def cache_key(tmp_path, monkeypatch):
    lib = tmp_path / "libs" / "libth_common.so"
    lib.parent.mkdir()
    monkeypatch.setattr(tensorrt_llm, "__file__", str(tmp_path / "__init__.py"))
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlSystemGetDriverVersion", lambda: b"580.178.04")
    monkeypatch.setattr(pynvml, "nvmlSystemGetCudaDriverVersion", lambda: 13000)
    config = MoeAdaptiveLoadBalancerConfig(num_slots=16, calibration_cache_dir=str(tmp_path))
    key = partial(calibrate.cache_path, config, IDENTITY)
    lib.write_text("kernels" * 1000)
    return lib, key, key()


@pytest.mark.parametrize(
    "module, name, value",
    [
        (pynvml, "nvmlSystemGetDriverVersion", lambda: b"580.200.01"),
        (pynvml, "nvmlSystemGetCudaDriverVersion", lambda: 13010),
        (torch.version, "cuda", "0.0-not-a-release"),
        (np, "__version__", "0.0.1"),
    ],
)
def test_a_driver_cuda_or_numpy_change_makes_a_new_key(
    cache_key, monkeypatch, tmp_path, module, name, value
):
    _, key, before = cache_key
    monkeypatch.setattr(module, name, value)
    after = key()  # a cache file, not a refusal string
    assert isinstance(before, Path) and isinstance(after, Path) and after.parent == tmp_path
    assert after != before


def test_concurrent_reinstall_preserves_the_winning_library_and_cache_key(cache_key, monkeypatch):
    lib, key, before = cache_key
    changed = "kernelz" * 1000

    def interrupted(part, target, replace=os.replace):
        monkeypatch.setattr(os, "replace", replace)
        assert calibrate.write_cache(target, lib.read_text()) is None
        os.utime(target, ns=(1, 1))
        assert key() == before and part.read_text() == changed
        raise PermissionError("outer writer failed")

    monkeypatch.setattr(os, "replace", interrupted)
    assert "PermissionError" in calibrate.write_cache(lib, changed)
    assert key() == before and list(lib.parent.iterdir()) == [lib]
    lib.write_text(changed)
    assert key() != before


def _entry_path(folder: Path, n: int) -> Path:
    return folder / f"{calibrate.digest(n)}.json"


def _entry(folder: Path, n: int) -> Path:
    """A calibration file of write time ``n`` s with its times, named like the cache's."""
    path = folder / f"{calibrate.digest(n)}.json"
    path.write_text(_calibration())
    path.with_suffix(".times.json").write_text(
        json.dumps({"8": {"model_us": [1.0], "us": [[2.0]]}})
    )
    for part in (path, path.with_suffix(".times.json")):
        os.utime(part, ns=(n * 10**9, n * 10**9))
    return path


def test_eviction_keeps_the_newest_and_never_touches_another_file(tmp_path):
    written = tmp_path / f"{'0' * 64}.json"
    assert calibrate.evict(written, 1) == [] and not list(tmp_path.iterdir())
    written.write_text("{}")  # keep=1 repro: the just-written key and another key's orphan
    foreign = tmp_path / f"{'a' * 64}.times.json"
    foreign.write_text("{}")
    old = _entry(tmp_path, 2)
    for name, text in (("notes.json", _calibration()), ("a.txt", ""), ("b" * 64 + ".json", "{")):
        (tmp_path / name).write_text(text)
    for n, change in enumerate(
        ({"schema": "other"}, {"version": 2}, {"buckets": []}, {"rates": {}})
    ):
        path = _entry(tmp_path, 10 + n)
        path.write_text(json.dumps(dict(json.loads(_calibration()), **change)))
    for n, row in enumerate(
        ([], {"8": 1.0}, {"8": {"us": [[1]]}}, {"8": {"model_us": [1], "us": [[]]}})
    ):
        (tmp_path / f"{calibrate.digest(('bad', n))}.times.json").write_text(json.dumps(row))
    old.with_suffix(".times.json").write_text("{}")  # foreign even beside a recognizable model
    before = set(tmp_path.iterdir())
    replays = {_entry_path(tmp_path, 10 + n).with_suffix(".times.json") for n in range(4)}
    assert calibrate.evict(written, 1) == [] and set(tmp_path.iterdir()) == before - {old} - replays


@pytest.mark.parametrize("beside", ["nothing", "a_rejected_calibration"])
def test_eviction_counts_times_without_their_calibration_by_their_own_write_time(tmp_path, beside):
    written, old, orphan, kept, newest = [_entry(tmp_path, n) for n in range(5)]
    orphan.unlink()
    newest.unlink()
    if beside == "a_rejected_calibration":
        orphan.write_text(json.dumps(dict(json.loads(_calibration()), version="1")))
    before = set(tmp_path.iterdir())
    assert calibrate.evict(written, 0) == [] and set(tmp_path.iterdir()) == before
    if beside == "a_rejected_calibration":
        before.add(orphan)
    assert calibrate.evict(written, 3) == []
    assert set(tmp_path.iterdir()) == before - {
        old,
        old.with_suffix(".times.json"),
        orphan.with_suffix(".times.json"),
    }


def test_eviction_counts_a_calibration_whose_untrusted_bucket_the_loader_normalizes(tmp_path):
    old = _entry(tmp_path, 1)
    doc = json.loads(old.read_text())
    doc["buckets"][1].update(scale=-1.0, held=False)
    old.write_text(json.dumps(doc))
    os.utime(old, ns=(10**9, 10**9))
    written = _entry(tmp_path, 9)
    assert calibrate.evict(written, 1) == []
    assert sorted(tmp_path.iterdir()) == sorted([written, written.with_suffix(".times.json")])


def test_eviction_tolerates_a_concurrent_delete_and_reports_a_failed_one(tmp_path, monkeypatch):
    old, written = [_entry(tmp_path, n) for n in range(1, 4)], _entry(tmp_path, 9)
    unlink = Path.unlink

    def racing(path, *args, **kwargs):
        if path == old[0]:  # another process evicted it after this one listed it
            unlink(path)
        if path == old[1]:
            raise PermissionError("read-only")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", racing)
    (failed,) = calibrate.evict(written, 1)
    assert str(old[1]) in failed and "PermissionError" in failed
    left = [
        written,
        written.with_suffix(".times.json"),
        old[1],
        old[1].with_suffix(".times.json"),
    ]
    assert sorted(tmp_path.iterdir()) == sorted(left)


def test_cache_key_is_stable_across_calls_and_order(cache_key, monkeypatch, tmp_path):
    _, key, before = cache_key
    reordered = dict(tactics={"16": "b", "8": "a"}, ep_size=4, device="GPU")
    canonical = dict(device="GPU", ep_size=4, tactics={"8": "a", "16": "b"})
    cfg = MoeAdaptiveLoadBalancerConfig(num_slots=16, calibration_cache_dir=str(tmp_path))
    urls_a = ["https://x/commit/2", "https://x/commit/1", "https://x/commit/2"]
    urls_b = ["https://x/commit/1", "https://x/commit/2"]
    dist_a = [SimpleNamespace(metadata=SimpleNamespace(get_all=lambda k: urls_a))]
    dist_b = [SimpleNamespace(metadata=SimpleNamespace(get_all=lambda k: urls_b))]
    assert key() == before
    monkeypatch.setattr(calibrate.importlib.metadata, "distributions", lambda **kw: dist_a)
    first = calibrate.cache_path(cfg, reordered)
    monkeypatch.setattr(calibrate.importlib.metadata, "distributions", lambda **kw: dist_b)
    second = calibrate.cache_path(cfg, canonical)
    assert isinstance(first, Path) and first == second


def test_eviction_spares_an_entry_refreshed_after_scan(tmp_path, monkeypatch):
    victim, older, written = _entry(tmp_path, 1), _entry(tmp_path, 2), _entry(tmp_path, 9)
    rates = {"hbm_bytes_per_s": 5e12, "fp4_dense_flops_per_s": 2e16}
    refreshed = json.dumps(dict(json.loads(_calibration()), rates=rates))
    stamp, seen = calibrate._file_stamp, []

    def refresh_before_check(path: Path):
        res = stamp(path)
        if path == victim and path in seen:  # scan recorded victim; refresh before evict unlinks
            seen.clear()
            replay = json.dumps({"8": {"model_us": [3.0], "us": [[4.0]]}})
            assert calibrate.write_cache(victim.with_suffix(".times.json"), replay) is None
            assert calibrate.write_cache(victim, refreshed) is None
            os.utime(victim, ns=(10**9, 10**9))  # same mtime_ns, new st_ino from os.replace
            return stamp(path)
        if path == victim:
            seen.append(path)
        return res

    monkeypatch.setattr(calibrate, "_file_stamp", refresh_before_check)
    assert calibrate.evict(written, 1) == []
    assert victim.exists() and victim.with_suffix(".times.json").exists()
    assert victim.read_text() == refreshed and not older.exists()


def test_cache_lock_serializes_writers_and_degrades_when_unwritable(tmp_path, monkeypatch):
    import time

    target = _entry_path(tmp_path, 42)
    times_path = target.with_suffix(".times.json")
    entered, b_ready, release_a = threading.Event(), threading.Event(), threading.Event()
    observed = []
    times_of = lambda v: json.dumps({"8": {"model_us": [v], "us": [[v]]}})  # noqa: E731

    def writer_a():
        with calibrate.cache_lock(target) as err:
            assert err is None and calibrate.write_cache(times_path, times_of(1.0)) is None
            entered.set()
            assert release_a.wait(5)
            doc = dict(json.loads(_calibration()), measurement={"trtllm_version": "A"})
            assert calibrate.write_cache(target, json.dumps(doc)) is None

    def writer_b():
        assert entered.wait(5)
        b_ready.set()
        with calibrate.cache_lock(target) as err:
            assert err is None
            ver = json.loads(target.read_text())["measurement"]["trtllm_version"]
            observed.append((ver, json.loads(times_path.read_text())["8"]["model_us"]))
            assert calibrate.write_cache(times_path, times_of(2.0)) is None
            doc = dict(json.loads(_calibration()), measurement={"trtllm_version": "B"})
            assert calibrate.write_cache(target, json.dumps(doc)) is None

    with ThreadPoolExecutor(2) as pool:
        fa, fb = pool.submit(writer_a), pool.submit(writer_b)
        assert b_ready.wait(5)
        probe_fd = os.open(tmp_path / calibrate.CACHE_LOCK, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)
        t0 = time.monotonic()
        with calibrate.cache_lock(target, timeout_s=0.05) as timed_out:
            assert timed_out == f"{target} lock timed out after 0.05s"
        assert time.monotonic() - t0 < 2.0
        release_a.set()
        fa.result(timeout=5)
        fb.result(timeout=5)
    assert observed == [("A", [1.0])]
    assert json.loads(target.read_text())["measurement"]["trtllm_version"] == "B"
    assert json.loads(times_path.read_text())["8"]["model_us"] == [2.0]

    def no_flock(fd, op):
        raise OSError(errno.ENOLCK, "no record locks available")

    monkeypatch.setattr(fcntl, "flock", no_flock)
    with calibrate.cache_lock(target) as err:
        assert err is not None and "not writable" in err and "no record locks" in err


@pytest.mark.parametrize("check_replay", [True, False])
def test_post_write_stat_error_is_a_cache_warning(tmp_path, monkeypatch, check_replay):
    target = _entry_path(tmp_path, 77)
    fault = target.with_suffix(".times.json") if check_replay else target
    is_file = Path.is_file

    def check(path):
        if path == fault and path.exists():
            raise OSError(errno.EIO, "post-write stat")
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", check)
    why, evicted = calibrate.publish_cache(target, _calibration(), {"8": {"us": [[1.0]]}})
    assert why and "post-write stat" in why and not evicted
    assert fault.exists() and target.exists() != check_replay


def test_publish_cache_preserves_winner_and_release_fault_stays_in_memory(tmp_path, monkeypatch):
    target = _entry_path(tmp_path, 77)
    replay = target.with_suffix(".times.json")
    doc_a = json.dumps(dict(json.loads(_calibration()), measurement={"trtllm_version": "win"}))
    times_a = {"8": {"model_us": [1.5], "us": [[1.5]]}}
    times_bad = {"8": {"model_us": [9.0], "us": [[9.0]]}}

    # Winner writes first; later failed hold-out must not clobber replay beside valid fit.
    assert calibrate.publish_cache(target, doc_a, times_a) == (None, [])
    assert calibrate.publish_cache(target, None, times_bad) == (None, [])
    assert json.loads(target.read_text())["measurement"]["trtllm_version"] == "win"
    assert json.loads(replay.read_text()) == times_a

    # Failed hold-out writes first on a fresh key; later valid run replaces replay and commits fit.
    fresh = _entry_path(tmp_path, 78)
    assert calibrate.publish_cache(fresh, None, times_bad) == (None, [])
    assert not fresh.exists() and json.loads(fresh.with_suffix(".times.json").read_text()) == (
        times_bad
    )
    assert calibrate.publish_cache(fresh, doc_a, times_a) == (None, [])
    assert json.loads(fresh.read_text())["measurement"]["trtllm_version"] == "win"
    assert json.loads(fresh.with_suffix(".times.json").read_text()) == times_a

    # Replay encoding or write failure skips committing the fit.
    unpub = _entry_path(tmp_path, 79)
    why, evicted = calibrate.publish_cache(unpub, doc_a, {"8": {"bad": object()}})
    assert why is not None and "not serializable" in why and evicted == [] and not unpub.exists()
    orig_write = calibrate.write_cache
    monkeypatch.setattr(
        calibrate,
        "write_cache",
        lambda p, t: "disk full" if str(p).endswith(".times.json") else orig_write(p, t),
    )
    why2, _ = calibrate.publish_cache(unpub, doc_a, times_a)
    assert why2 == "disk full" and not unpub.exists()
    monkeypatch.setattr(calibrate, "write_cache", orig_write)

    # Close OSError on lock release warns once, closes fd once, and never masks a body exception.
    real_open, real_close = os.open, os.close
    lock_fds, closed_fds, unlock_ops = set(), [], []
    real_flock = fcntl.flock
    monkeypatch.setattr(
        fcntl,
        "flock",
        lambda fd, op: unlock_ops.append(op) if op == fcntl.LOCK_UN else real_flock(fd, op),
    )

    def track_open(path, flags, mode=0o777):
        fd = real_open(path, flags, mode)
        if str(path).endswith(calibrate.CACHE_LOCK):
            lock_fds.add(fd)
        return fd

    def faulty_close(fd: int) -> None:
        if fd not in lock_fds:
            real_close(fd)
            return
        lock_fds.discard(fd)
        closed_fds.append(fd)
        real_close(fd)
        raise OSError(errno.EIO, "nfs close error")

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "close", faulty_close)
    with calibrate.cache_lock(unpub) as locked:
        assert locked is None
    assert len(closed_fds) == 1 and unlock_ops == []
    with pytest.raises(ValueError, match="body boom"):
        with calibrate.cache_lock(unpub):
            raise ValueError("body boom")
    assert len(closed_fds) == 2
