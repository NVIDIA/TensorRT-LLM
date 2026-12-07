# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KernelBuilder: in build mode, an op's calls list the kernels of the shapes its BuildConfig
sweeps and build them on the rank's worker processes, and go on once they are built; in
inference mode nothing is listed.

The builds are build_pool_targets.py's, which write a file, so no GPU is needed.
"""

import os
import threading
import time

import build_pool_targets as targets
import pytest

from tensorrt_llm import _jit_share
from tensorrt_llm._torch import build_pool, kernel_builder
from tensorrt_llm._torch.build_pool import BuildPool
from tensorrt_llm._torch.kernel_builder import (
    BuildConfig,
    BuildStrategy,
    BuildTask,
    DynamicSpec,
    KernelBuilder,
)

pytestmark = pytest.mark.cpu_only


_RECORD = f"{targets.__name__}:record"
_FAIL = f"{targets.__name__}:fail"


@pytest.fixture
def builder(monkeypatch, tmp_path):
    """This process's KernelBuilder, and a BuildPool of up to two workers that import
    build_pool_targets."""
    original = build_pool._worker_env
    here = os.path.dirname(os.path.abspath(targets.__file__))

    def worker_env():
        env = original()
        env[targets.IN_WORKER_ENV] = "1"
        env["PYTHONPATH"] = os.pathsep.join(p for p in (here, env.get("PYTHONPATH")) if p)
        return env

    monkeypatch.setattr(build_pool, "_worker_env", worker_env)
    rank = BuildPool(workers=2, enabled=True, store=str(tmp_path / "store"))
    monkeypatch.setattr(BuildPool, "_instance", rank)
    kb = KernelBuilder(enabled=True)
    monkeypatch.setattr(KernelBuilder, "_instance", kb)
    yield kb
    rank.stop()


@pytest.fixture
def cpu_autotuner(monkeypatch):
    """A fresh AutoTuner for the Rehearsal to join the builds of. Its profiling cache records
    the device, which a CPU-only run has none of."""
    import torch

    from tensorrt_llm._torch.autotuner import AutoTuner

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (0, 0))
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())


def _lister(tmp_path, calls):
    """A list_builds that records the shapes it is asked for and builds one file per shape."""

    def list_builds(shapes):
        calls.append([shape["m"] for shape in shapes])
        return [
            ((shape["m"],), BuildTask(_RECORD, (str(tmp_path / f"m{shape['m']}"), shape["m"])))
            for shape in shapes
        ]

    return list_builds


_CONFIG = BuildConfig(
    (DynamicSpec("m", lambda m: range(1, m + 1)),),
    use_build_pool_in_warmup=True,
    use_build_pool_in_rehearsal=True,
)


def _record(path, value, config=_CONFIG):
    return BuildTask(_RECORD, (str(path), value)), config


def test_a_build_config_sweeps_the_buckets_with_the_call_value():
    config = BuildConfig((DynamicSpec("m", (1, 4)), DynamicSpec("splits", (1, 2))))
    shapes = config.shapes({"m": 3, "splits": 1})
    assert shapes == [{"m": m, "splits": s} for m in (1, 3, 4) for s in (1, 2)]


def test_in_inference_mode_an_op_lists_and_builds_nothing(builder, tmp_path):
    calls = []
    builder.prebuild("op", "sig", _CONFIG, {"m": 3}, _lister(tmp_path, calls))
    builder.build("op", [("k", *_record(tmp_path / "x", 0))])
    assert calls == [] and not (tmp_path / "x").exists()


def test_in_build_mode_a_call_goes_on_once_the_workers_built_each_shape_swept(builder, tmp_path):
    calls = []
    list_builds = _lister(tmp_path, calls)
    with builder.build_pass("test"):
        builder.prebuild("op", "sig", _CONFIG, {"m": 3}, list_builds)
        assert all((tmp_path / f"m{m}").exists() for m in (1, 2, 3))
        # The same call lists nothing new; a larger one lists only the shapes not listed yet.
        builder.prebuild("op", "sig", _CONFIG, {"m": 3}, list_builds)
        builder.prebuild("op", "sig", _CONFIG, {"m": 5}, list_builds)
        assert (tmp_path / "m5").exists()
    assert calls == [[1, 2, 3], [4, 5]]
    for m in range(1, 6):
        value, pid = (tmp_path / f"m{m}").read_text().split()
        assert int(value) == m and int(pid) != os.getpid()
    stats = builder.stats("op")
    assert (stats.signatures, stats.built) == (1, 5)
    # The pass stopped the workers.
    assert BuildPool.get()._pool is None


def test_a_build_asked_for_again_is_not_built_again(builder, tmp_path):
    with builder.build_pass("test"):
        builder.build("op", [("k", *_record(tmp_path / "k", 1))])
        (tmp_path / "k").unlink()
        builder.build("op", [("k", *_record(tmp_path / "k", 1))])
    assert not (tmp_path / "k").exists()
    assert builder.stats("op").built == 1


def test_a_listing_that_fails_leaves_the_kernels_to_the_op(builder, tmp_path):
    def list_builds(shapes):
        raise RuntimeError("no listing")

    with builder.build_pass("test"):
        builder.prebuild("op", "sig", _CONFIG, {"m": 2}, list_builds)
    assert builder.stats("op").built == 0


def test_a_build_the_workers_do_not_take_or_that_fails_is_left_to_the_op(builder, tmp_path):
    with builder.build_pass("test"):
        builder.build(
            "op",
            [
                ("lambda", BuildTask(_RECORD, (lambda: 0, 0)), _CONFIG),
                ("fails", BuildTask(_FAIL), _CONFIG),
            ],
        )
    stats = builder.stats("op")
    assert (stats.built, stats.failed, stats.inline) == (0, 1, 1)


def test_only_the_memory_profiling_warmup_is_build_mode(builder):
    # A warmup with the final KV cache builds in this process.
    with builder.warmup_pass("final_executor"):
        assert not builder.active()
    with builder.warmup_pass("memory_profiling"):
        assert builder.active()


def test_with_kernel_builder_off_nothing_is_listed(monkeypatch, tmp_path):
    monkeypatch.setenv("TLLM_KERNEL_BUILDER", "0")
    kb = KernelBuilder()
    calls = []
    with kb.build_pass("test"):
        assert not kb.active()
        kb.prebuild("op", "sig", _CONFIG, {"m": 2}, _lister(tmp_path, calls))
    assert calls == []


def test_in_build_mode_an_op_off_the_build_pool_lists_and_builds_nothing(builder, tmp_path):
    calls = []
    config = BuildConfig(_CONFIG.dynamic_specs)
    with builder.build_pass("test"):
        # The op builds its kernels on first use.
        builder.prebuild("op", "sig", config, {"m": 2}, _lister(tmp_path, calls))
        builder.build("op", [("k", *_record(tmp_path / "k", 1, config))])
    assert calls == [] and not (tmp_path / "k").exists()
    assert builder.stats("op").inline == 1


@pytest.fixture
def cute(monkeypatch):
    """build_pool_targets' stand-in CuTe DSL compile function, whose kernels the workers export
    to the rank's store and this process loads from there."""
    monkeypatch.setattr(_jit_share, "_load_kernel", targets.load_kernel)
    monkeypatch.setattr(_jit_share, "_cute_identity", lambda: targets.IDENTITY)
    targets.compile_kernel.cache_clear()
    yield targets.compile_kernel
    targets.compile_kernel.cache_clear()


def _kernels(*arg_lists):
    return [(targets.compile_kernel, args) for args in arg_lists]


def test_in_build_mode_listed_kernels_build_in_worker_processes(builder, cute):
    with builder.build_pass("test"):
        assert builder.build_kernels(_kernels((1,), (2,), (1,))) == 2
        # Built, and loaded by the calls.
        assert cute.cache_info().currsize == 2
    assert all(cute(value).pid != os.getpid() for value in (1, 2))
    stats = builder.stats(targets.NAME)
    assert (stats.built, stats.inline) == (2, 0)
    report = "\n".join(builder.report("test"))
    assert f"{targets.NAME}: 2 kernels built in worker processes" in report


def test_in_inference_mode_listed_kernels_compile_in_their_calls(builder, cute):
    assert builder.build_kernels(_kernels((3,))) == 1
    assert cute(3).pid == os.getpid()
    assert builder.stats(targets.NAME).built == 0


def test_in_build_mode_a_function_off_the_build_pool_compiles_in_its_calls(builder, cute):
    in_rank = targets.compile_kernel_in_rank
    in_rank.cache_clear()
    with builder.build_pass("test"):
        assert builder.build_kernels([(in_rank, (50,)), (in_rank, (51,))]) == 2
    assert all(in_rank(value).pid == os.getpid() for value in (50, 51))
    stats = builder.stats(in_rank._compiler.name)
    assert (stats.built, stats.inline) == (0, 2)


def test_a_listed_function_that_is_not_process_built_is_called(builder, cute):
    calls = []

    def compile_here(value):
        calls.append(value)

    assert builder.build_kernels([(compile_here, (1,)), (compile_here, (1,))]) == 1
    with builder.build_pass("test"):
        assert builder.build_kernels([(compile_here, (2,)), (cute, (4,))]) == 2
    assert calls == [1, 2]
    assert cute(4).pid != os.getpid()


_HOLD = f"{targets.__name__}:hold"


def test_a_rehearsal_queues_its_builds_and_join_waits_for_them(builder, tmp_path):
    started, release = tmp_path / "started", tmp_path / "release"
    hold = BuildTask(_HOLD, (str(started), str(release), 60.0))
    with BuildPool.get().pass_scope(overlapped=True):
        with builder.rehearsal():
            assert builder.rehearsing() and builder.active()
            # The call goes on while its build runs: it waits for the file created below.
            builder.build("op", [("k", hold, _CONFIG)])
        assert not builder.rehearsing()
        release.write_text("")
        builder.join()
    assert started.exists()
    assert builder.stats("op").built == 1


def test_in_a_rehearsal_listed_kernels_build_in_workers_and_none_compiles_here(builder, cute):
    with BuildPool.get().pass_scope(overlapped=True):
        with builder.rehearsal():
            assert builder.build_kernels(_kernels((60,), (61,))) == 2
            assert cute.cache_info().currsize == 0
        builder.join()
    assert all(cute(value).pid != os.getpid() for value in (60, 61))
    assert builder.stats(targets.NAME).built == 2


def test_in_a_rehearsal_a_thread_safe_op_builds_on_the_threads(builder, tmp_path):
    safe = BuildConfig(_CONFIG.dynamic_specs, use_build_pool_in_rehearsal=True, thread_safe=True)
    unsafe = BuildConfig(_CONFIG.dynamic_specs, use_build_pool_in_rehearsal=True)
    pool = BuildPool.get()
    with pool.pass_scope(overlapped=True):
        with builder.rehearsal():
            builder.build("safe", [("k", *_record(tmp_path / "safe", 1, safe))])
            builder.build("unsafe", [("k", *_record(tmp_path / "unsafe", 2, unsafe))])
        builder.join()
        assert pool.threads.join() == {"built": 1}
    # A build the threads cannot take goes to a worker.
    assert int((tmp_path / "safe").read_text().split()[1]) == os.getpid()
    assert int((tmp_path / "unsafe").read_text().split()[1]) != os.getpid()
    assert (builder.stats("safe").threads, builder.stats("unsafe").built) == (1, 1)


def test_each_mode_builds_only_the_ops_that_use_the_build_pool_in_it(builder, tmp_path):
    warmup = BuildConfig(_CONFIG.dynamic_specs, use_build_pool_in_warmup=True)
    rehearsal = BuildConfig(_CONFIG.dynamic_specs, use_build_pool_in_rehearsal=True)
    with builder.build_pass("warmup"):
        builder.build("op", [("w1", *_record(tmp_path / "w1", 1, warmup))])
        builder.build("op", [("r1", *_record(tmp_path / "r1", 2, rehearsal))])
    with BuildPool.get().pass_scope(overlapped=True):
        with builder.rehearsal():
            builder.build("op", [("w2", *_record(tmp_path / "w2", 3, warmup))])
            builder.build("op", [("r2", *_record(tmp_path / "r2", 4, rehearsal))])
        builder.join()
    built = [(tmp_path / name).exists() for name in ("w1", "r1", "w2", "r2")]
    assert built == [True, False, False, True]
    assert builder.stats("op").inline == 2


def test_in_a_rehearsal_a_function_off_the_build_pool_compiles_in_its_calls(builder, cute):
    in_rank = targets.compile_kernel_in_rank
    in_rank.cache_clear()
    with BuildPool.get().pass_scope(overlapped=True):
        with builder.rehearsal():
            assert builder.build_kernels([(in_rank, (70,))]) == 1
            assert in_rank.cache_info().currsize == 1
        builder.join()
    assert in_rank(70).pid == os.getpid()


@pytest.mark.usefixtures("cpu_autotuner")
def test_a_rehearsal_that_fails_ends_its_builds_and_forgets_them(builder, tmp_path):
    from tensorrt_llm._torch.pyexecutor.rehearsal import Rehearsal

    # The build runs until it times out: nothing creates its release file.
    hold = BuildTask(_HOLD, (str(tmp_path / "started"), str(tmp_path / "release"), 3.0))
    with pytest.raises(RuntimeError, match="the load failed"):
        with Rehearsal():
            with builder.rehearsal():
                builder.build("op", [("k", hold, _CONFIG)])
            raise RuntimeError("the load failed")
    pool = BuildPool.get()
    assert pool._pool is None and not pool.accepting()
    assert builder._pending == [] and builder.stats("op").built == 0


@pytest.mark.usefixtures("cpu_autotuner")
def test_rehearsal_join_refuses_builds_when_free_memory_stays_below_margin(
    builder, monkeypatch, tmp_path
):
    from tensorrt_llm._torch.pyexecutor.rehearsal import Rehearsal

    # Free memory stays below _MIN_FREE_GPU_BYTES (8 GiB) after the checkpoint load:
    # Rehearsal.join() must end overlapped patience before waiting so builds that still do
    # not fit are refused instead of hanging startup, while zero-byte thread builds still run.
    monkeypatch.setattr(build_pool, "_gpu_has_room", lambda reserved=0: True)
    monkeypatch.setattr(build_pool, "_free_gpu_bytes", lambda device: 4 << 30)
    thread_done = threading.Event()
    safe = BuildConfig(_CONFIG.dynamic_specs, use_build_pool_in_rehearsal=True, thread_safe=True)
    with Rehearsal() as rehearsal:
        pool = BuildPool.get()
        with builder.rehearsal():
            builder.build("op", [("k", *_record(tmp_path / "worker", 1))])
            builder.build("triton", [("t", *_record(tmp_path / "thread", 2, safe))])
            pool.threads.submit(thread_done.set, "triton", need_bytes=0)
            nonzero = pool.threads.submit(lambda: None, "gpu_thread", need_bytes=1 << 30)
        # Zero-byte thread builds finish even while overlapped with free memory below margin.
        assert thread_done.wait(timeout=10.0)
        assert pool.overlapping()
        error = []

        def run_join():
            try:
                rehearsal.join()
            except BaseException as exc:  # noqa: BLE001
                error.append(exc)

        joiner = threading.Thread(target=run_join, daemon=True)
        joiner.start()
        joiner.join(timeout=30.0)
        assert not joiner.is_alive(), "Rehearsal.join() hung with free GPU memory below margin"
        assert not error, error[0]
    assert not pool.overlapping() and not pool.accepting()
    assert builder.stats("op").inline == 1 and not (tmp_path / "worker").exists()
    assert builder.stats("triton").threads == 1 and (tmp_path / "thread").exists()
    assert nonzero.status == "refused"


def test_with_the_rehearsal_off_a_rehearsal_lists_and_builds_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv(kernel_builder.REHEARSAL_ENV, "0")
    kb = KernelBuilder(enabled=True)
    assert not kb.rehearse
    with kb.rehearsal():
        assert not kb.rehearsing() and not kb.active()
        kb.build("op", [("k", *_record(tmp_path / "x", 0))])
    assert not (tmp_path / "x").exists()


@pytest.fixture
def shared(monkeypatch, tmp_path):
    """Ranks that share their JIT builds through a directory."""
    share = tmp_path / "share"
    share.mkdir()
    monkeypatch.setenv(_jit_share.SHARE_DIR_ENV, str(share))
    monkeypatch.setattr(_jit_share, "enabled", lambda: True)
    return share


def _shared_config(scope="here"):
    return BuildConfig(
        strategy=BuildStrategy.SHARED,
        share_scope=lambda: scope,
        use_build_pool_in_warmup=True,
        use_build_pool_in_rehearsal=True,
    )


def test_ranks_split_shared_builds(builder, shared, tmp_path):
    other = KernelBuilder(enabled=True)  # Another rank of the launch.
    with builder.build_pass("a"):
        builder.build("op", [("k", *_record(tmp_path / "k", 1, _shared_config()))])
    with other.build_pass("b"):
        # The other rank finds the build made, and makes nothing.
        other.build("op", [("k", *_record(tmp_path / "k2", 1, _shared_config()))])
    assert (tmp_path / "k").exists() and not (tmp_path / "k2").exists()
    assert (builder.stats("op").built, other.stats("op").present) == (1, 1)
    assert other.stats("op").elsewhere == 0


def test_ranks_whose_kernels_land_apart_build_their_own(builder, shared, tmp_path):
    other = KernelBuilder(enabled=True)
    with builder.build_pass("a"):
        builder.build("op", [("k", *_record(tmp_path / "a", 1, _shared_config("a")))])
    with other.build_pass("b"):
        other.build("op", [("k", *_record(tmp_path / "b", 1, _shared_config("b")))])
    assert (tmp_path / "a").exists() and (tmp_path / "b").exists()


def test_a_listed_build_of_its_own_config_is_split_as_its_config_says(builder, shared, tmp_path):
    def list_builds(shapes):
        return [
            ("own", *_record(tmp_path / "own", 1, _shared_config())),
            ("op's", *_record(tmp_path / "op", 2)[:1]),
        ]

    with builder.build_pass("a"):
        builder.prebuild("op", "sig", _CONFIG, {"m": 1}, list_builds)
    assert (tmp_path / "own").exists() and (tmp_path / "op").exists()
    # Only the SHARED build was claimed.
    own = kernel_builder._claim_files("op", "own", "here")
    claims = sorted(os.listdir(shared / "kernel_builder"))
    assert claims == sorted(os.path.basename(path) for path in (own.claim, own.done))


def test_a_shared_build_marks_its_end_for_the_other_ranks(builder, shared, tmp_path):
    with builder.build_pass("a"):
        builder.build(
            "op",
            [
                ("made", *_record(tmp_path / "made", 1, _shared_config())),
                ("fails", BuildTask(_FAIL), _shared_config()),
            ],
        )
    made = kernel_builder._claim_files("op", "made", "here")
    fails = kernel_builder._claim_files("op", "fails", "here")
    assert all(os.path.exists(path) for path in (made.claim, made.done))
    assert not os.path.exists(made.failed)
    assert all(os.path.exists(path) for path in (fails.claim, fails.failed))
    assert not os.path.exists(fails.done)


def _claimed_elsewhere(key):
    """Claim ``("op", key)`` for another rank, whose worker has started it."""
    claim = kernel_builder._claim_files("op", key, "here")
    os.makedirs(os.path.dirname(claim.claim), exist_ok=True)
    open(claim.claim, "w").close()
    return claim


def _ends_elsewhere(monkeypatch, path):
    """Once this rank's workers found its builds claimed, the other rank's build creates
    ``path`` (its done or failed mark)."""
    pool = BuildPool.get()
    submit = pool.submit
    timers = []

    def submit_then_end_elsewhere(builds, on_done=None):
        batch = submit(builds, on_done)
        batch.wait()
        timers.append(threading.Timer(0.5, lambda: open(path, "w").close()))
        timers[-1].start()
        return batch

    monkeypatch.setattr(pool, "submit", submit_then_end_elsewhere)
    return timers


def test_a_rank_waits_for_a_build_another_rank_claimed(builder, shared, tmp_path, monkeypatch):
    claim = _claimed_elsewhere("k")
    timers = _ends_elsewhere(monkeypatch, claim.done)
    with builder.build_pass("a"):
        builder.build("op", [("k", *_record(tmp_path / "x", 1, _shared_config()))])
        # The call went on once the other rank's build had ended.
        assert os.path.exists(claim.done)
    for timer in timers:
        timer.join()
    assert not (tmp_path / "x").exists()
    assert builder.stats("op").elsewhere == 1


def test_a_rank_stops_waiting_for_a_build_that_failed_elsewhere(
    builder, shared, tmp_path, monkeypatch
):
    monkeypatch.setenv("TLLM_JIT_SHARE_WAIT_S", "120")
    claim = _claimed_elsewhere("k")
    timers = _ends_elsewhere(monkeypatch, claim.failed)
    with builder.build_pass("a"):
        start = time.monotonic()
        builder.build("op", [("k", *_record(tmp_path / "x", 1, _shared_config()))])
        assert time.monotonic() - start < 60
    for timer in timers:
        timer.join()
    # The op builds it on first use.
    assert not (tmp_path / "x").exists()


def test_in_a_rehearsal_the_threads_split_shared_builds_with_the_other_ranks(
    builder, shared, tmp_path, monkeypatch
):
    monkeypatch.setenv("TLLM_JIT_SHARE_WAIT_S", "60")
    pool = BuildPool.get()
    config = BuildConfig(
        strategy=BuildStrategy.SHARED,
        share_scope=lambda: "here",
        use_build_pool_in_rehearsal=True,
        thread_safe=True,
    )
    made = _claimed_elsewhere("made")
    open(made.done, "w").close()  # Another rank made it.
    theirs = _claimed_elsewhere("theirs")  # Another rank is making it.
    builds = [(key, *_record(tmp_path / key, 1, config)) for key in ("mine", "made", "theirs")]
    with pool.pass_scope(overlapped=True):
        with builder.rehearsal():
            builder.build("op", builds)
        # The threads made only the build no other rank had claimed.
        assert pool.threads.join() == {"built": 1, "present": 1, "claimed": 1}
        timer = threading.Timer(0.5, lambda: open(theirs.done, "w").close())
        timer.start()
        builder.join()
        # The join went on once the other rank's build had ended.
        assert os.path.exists(theirs.done)
    timer.join()
    assert int((tmp_path / "mine").read_text().split()[1]) == os.getpid()
    assert not (tmp_path / "made").exists() and not (tmp_path / "theirs").exists()
    assert os.path.exists(kernel_builder._claim_files("op", "mine", "here").done)
    assert (builder.stats("op").threads, builder.stats("op").elsewhere) == (1, 2)
