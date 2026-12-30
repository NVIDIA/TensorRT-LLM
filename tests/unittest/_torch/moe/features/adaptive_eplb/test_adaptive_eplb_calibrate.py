# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive EPLB calibration cache and sampling designs."""

import dataclasses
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
from _torch.moe.features.adaptive_eplb._calibration import _calibration

import tensorrt_llm
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import calibrate, policy
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import ExpertGeometry, TimeModel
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


# Natural designs


# EP4, 8 home experts and 2 spare slots per GPU, top-4: a bucket of 16 tokens per GPU routes 256
# rows, 8 per expert, within one tile of 32 rows.
EP, HOMES, M, K, TILE = 4, 8, 10, 4, 32
E = EP * HOMES


def geometry(tokens: int, slots: int = M) -> SimpleNamespace:
    return SimpleNamespace(ep=EP, M=slots, T=tokens, K=K, tile=TILE)


def test_natural_designs_pair_one_load_on_the_home_and_a_planned_layout():
    g = geometry(16)
    xs, replicas = calibrate.natural_designs(g, 6, np.random.default_rng(0), E)
    assert xs.shape == (12, EP, M) and replicas.tolist()[::2] == [0] * 6
    most = policy.active_slots(ExpertGeometry(E, EP * M, EP))
    assert all(1 <= n <= most - E for n in replicas[1::2])
    assert (xs.sum((1, 2)) == EP * g.T * K).all()  # every token routes top_k rows
    home, plan = xs[0::2], xs[1::2]
    # A slot takes 64 rows (a token once): the hot expert takes one tile, then two, in turn; with
    # one, no slot goes beyond it.
    hot = np.ceil(home.max((1, 2)) / TILE).astype(int)
    assert hot.tolist() == [1, 2] * 3 and (xs[::4] <= TILE).all() and (xs[1::4] <= TILE).all()
    assert (home[:, :, HOMES:] == 0).all()  # the home design leaves the spare slots empty
    assert ((home[:, :, :HOMES] > 0).mean() > 0.9) and ((plan[:, :, HOMES:] > 0).any((1, 2))).all()
    for x in xs:
        routes = []
        for rank in range(EP):
            ids = calibrate.forced_routes(x, rank, K)
            assert ids.shape == (g.T, K) and all(len(set(row)) == K for row in ids.tolist())
            routes.append(ids.ravel())
        counts = np.bincount(np.concatenate(routes), minlength=x.size)
        np.testing.assert_array_equal(counts, x.ravel())
    again, _ = calibrate.natural_designs(g, 6, np.random.default_rng(0), E)
    assert np.array_equal(xs, again)  # every rank draws the same designs


def test_natural_designs_of_rows_beyond_a_tile_stay_within_a_token_per_slot():
    g = geometry(160)  # 2560 rows per GPU, 80 per expert: more than a tile each
    xs, _ = calibrate.natural_designs(g, 8, np.random.default_rng(1), E)
    assert (xs <= EP * g.T).all() and (xs.sum((1, 2)) == EP * g.T * K).all()
    hot = np.ceil(xs[0::2].max((1, 2)) / TILE).astype(int)
    assert hot.tolist() == [3, 4, 5, 6] * 2  # from the 3 tiles of an expert at the mean, 3 more


def test_no_natural_designs_without_spare_slots():
    xs, replicas = calibrate.natural_designs(geometry(16, HOMES), 4, np.random.default_rng(0), E)
    assert xs.shape == (0, EP, HOMES) and replicas.shape == (0,)


@pytest.mark.parametrize("extra", [0.0, 0.5])
def test_the_replica_cost_is_the_time_the_model_misses_per_replica(extra):
    g = geometry(16)
    xs, replicas = calibrate.natural_designs(g, 16, np.random.default_rng(2), E)
    p = (calibrate.model_terms(xs, TILE) @ np.r_[50.0, TILE, 1, TILE / 2]).max(1)
    noise = np.random.default_rng(3).normal(0.0, 0.2, len(xs))
    y = 7.0 + 0.01 * p + extra * replicas + noise
    us, se = calibrate.replica_cost(p, y, replicas, 0.01, np.random.default_rng(4), draws=200)
    assert abs(us - extra) < 3 * se and se < 0.05


class Backend:
    """A backend whose time model is TimeModel(1, 2, 3, 4) at rates (1e12, 1e12)."""

    def decode_time_model(self, expert_bytes, rates, tile_rows):
        fields = dict(per_active_slot_us=1e12 / rates[0], per_extra_tile_us=2.0 * tile_rows / 8)
        fields.update(per_row_us=3.0, hot_slot_extra_tile_us=4.0 * tile_rows / 8)
        return dict(fields, scale=1.0, tile_rows=tile_rows)


def timer(extra: float):
    """Times a model of read cost 6 us at scale 0.01 with noise of its own per design index; the
    natural designs (after the ``designs`` random ones) ``extra`` us more per replica with rows (a
    spare slot with rows)."""

    class Timer:
        host_us = 1.0

        def __init__(self, designs: int) -> None:
            self.n = designs

        def designs(self, tokens, top_k, xs):
            unit = np.r_[6.0, 2.0 * TILE / 8, 3, TILE / 2]
            truth = (calibrate.model_terms(xs, TILE) @ unit).max(1)
            truth[self.n :] += extra / 0.01 * (xs[self.n :, :, HOMES:] > 0).sum((1, 2))
            draws = [np.random.default_rng([tokens, i]).normal(0, 0.002, 3) for i in range(len(xs))]
            return 5.0 + 0.01 * truth + np.stack(draws, 1)

        def fixed(self, tokens, top_k, xs):
            draws = np.random.default_rng(tokens).normal(0, 0.01, (3, len(xs), 3))
            return np.zeros((3, len(xs), 3)) + [0.0, 0.0, 2.0] + draws

    return Timer


def run(extra: float, tokens=(16, 32)):
    settings = calibrate.Settings(
        designs=32, fixed_designs=4, reps=3, iters=1, warmup=0, holdout_z=3.0
    )
    identity = dict(ep_size=EP, top_k=K, tile_rows={str(t): TILE for t in tokens})
    text, why, times = calibrate.calibrate(
        Backend(),
        list(tokens),
        identity=identity,
        expert_bytes=1,
        num_experts=E,
        num_slots=EP * M,
        rank=0,
        gather=lambda value: [value],
        settings=settings,
        timer=timer(extra)(settings.designs),
    )
    return {b["tokens"]: b for b in json.loads(text)["buckets"]}, why, times


FIT = ("scale", "se", "holdout_z", "held", "per_active_slot_us", "rmse_us", "median_us", "route_us")


def test_a_calibration_fits_its_random_designs_alone_and_prices_the_replicas_they_miss(
    monkeypatch,
):
    buckets, why, times = run(0.05)
    assert why is None
    assert set(buckets) == {16, 32}
    for t, bucket in buckets.items():
        assert bucket["held"] and bucket["designs"] == 32 and bucket["natural_designs"] == 8
        assert len(times[str(t)]["model_us"]) == 40 and len(times[str(t)]["us"][0]) == 40
        assert bucket["per_active_slot_us"] == pytest.approx(6.0, rel=0.05)
        assert bucket["scale"] == pytest.approx(0.01, rel=0.05)
        assert bucket["replica_us"] == pytest.approx(0.05, rel=0.2)
    clean, why, _ = run(0.0)
    assert why is None
    assert set(clean) == {16, 32}
    assert all("replica_us" not in b for b in clean.values())
    # Without the natural designs the random designs fit alike: the fit takes them alone.
    alone = calibrate.natural_designs
    monkeypatch.setattr(calibrate, "natural_designs", lambda g, n, rng, e: alone(g, 0, rng, e))
    before, why, _ = run(0.05)
    assert why is None
    assert set(before) == {16, 32}
    for t in buckets:
        assert {k: before[t][k] for k in FIT} == {k: buckets[t][k] for k in FIT}
        assert before[t]["natural_designs"] == 0 and "replica_us" not in before[t]


def test_the_cached_replica_cost_prices_its_bucket_alone(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer

    buckets, why, _ = run(0.05)
    assert why is None
    doc = dict(schema=calibrate.CALIBRATION[0], version=calibrate.CALIBRATION[1])
    identity = dict(ep_size=EP, top_k=K, tile_rows={"16": TILE, "32": TILE}, tactics={})
    doc.update(identity=identity, rates=dict(hbm_bytes_per_s=1e12, fp4_dense_flops_per_s=1e12))
    del buckets[16]["replica_us"]  # a bucket whose pairs resolve no cost
    doc.update(buckets=list(buckets.values()), measurement={})
    model, why = balancer.load_time_model(
        Backend(), "cache", 1, identity, [16, 32], json.dumps(doc)
    )
    assert why is None and [len(bucket) for bucket in model.scales] == [7, 8]
    assert model.at(16 * K).replica_us == 0.0
    assert model.at(32 * K).replica_us == pytest.approx(buckets[32]["replica_us"])
    assert model.replica_us == model.at(32 * K).replica_us  # the largest bucket's, as its scale


def test_the_time_model_prices_the_replicas_of_its_bucket():
    model = TimeModel(1.0, 0.0, 0.01, 0.0, 1.0, 32)
    scales = ((16, 1.0, 1.0, 0.0, False, 32, True), (64, 1.0, 1.0, 0.0, False, 32, True, 0.5))
    model = dataclasses.replace(model, scales=scales)
    assert model.at(10).replica_us == 0.0 and model.at(40).replica_us == 0.5
    g = ExpertGeometry(E, EP * M, EP)
    home = np.tile(g.home_layout(), (1, 1))
    load = np.full((1, E), 64.0)
    load[0, 0] = 512.0  # one hot expert: a replica of it on another GPU halves its GPU's rows
    plan = policy.plan_layout(load[0], g, home[0], home[0], E + 1).layout[None]
    shares = policy.solve_shares(load[0], plan[0], g)[None]
    ones = (home >= 0).astype(float)
    free = policy.evaluate_gains(load, home, ones, plan, shares, model.at(10), g)
    priced = policy.evaluate_gains(load, home, ones, plan, shares, model.at(40), g)
    assert free[0] > 0.0 and priced[0] == pytest.approx(free[0] - 0.5 / 1e3)
