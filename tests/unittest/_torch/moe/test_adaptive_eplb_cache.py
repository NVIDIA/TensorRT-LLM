# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB calibration cache: its key and its eviction."""

import json
import os
from functools import partial
from pathlib import Path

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
    # The times beside the four files that are no calibration are entries of their own, and go.
    replays = {_entry_path(tmp_path, 10 + n).with_suffix(".times.json") for n in range(4)}
    assert calibrate.evict(written, 1) == [] and set(tmp_path.iterdir()) == before - {old} - replays


@pytest.mark.parametrize("beside", ["nothing", "a_rejected_calibration"])
def test_eviction_counts_times_without_their_calibration_by_their_own_write_time(tmp_path, beside):
    """Times whose calibration is gone, or whose ``<key>.json`` is no calibration the loader takes (a
    stale one, say, beside the replay of a new fit that held no bucket), count by their own write
    time; such a ``<key>.json`` is never deleted."""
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
    """A fit can leave a bucket a nonpositive scale (not held); the loader still takes the file for
    its trusted bucket, so eviction counts it as an entry too."""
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
    left = [written, written.with_suffix(".times.json"), old[1]]
    assert sorted(tmp_path.iterdir()) == sorted(left)
