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
"""Processes share their ``cute.compile`` results through TRTLLM_CUTE_DSL_CACHE_DIR."""

import errno
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm import _jit_share
from tensorrt_llm._torch import cute_dsl_file_cache as file_cache
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

# Compiles one TVM-FFI kernel with symbolic sizes and the scale in argv, runs it and prints a digest
# of its output.
_CHILD = r"""
import hashlib
import json
import sys

import cutlass
import cutlass.cute as cute
import torch

import tensorrt_llm._torch.cute_dsl_utils  # noqa: F401

SCALE = float(sys.argv[1])


@cute.kernel
def axpy_kernel(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 128 + tidx
    if i < cute.size(x):
        out[i] = x[i] * SCALE + y[i]


@cute.jit
def axpy(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, stream):
    n = cute.size(x)
    axpy_kernel(x, y, out).launch(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)


n = cute.sym_int()
fake = [
    cute.runtime.make_fake_compact_tensor(cutlass.Float32, (n,), stride_order=(0,))
    for _ in range(3)
]
stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
compiled = cute.compile(axpy, *fake, stream, options="--enable-tvm-ffi")
x = torch.arange(-2000, 3011, dtype=torch.float32, device="cuda")
y = torch.arange(5011, dtype=torch.float32, device="cuda").flip(0)
out = torch.empty_like(x)
compiled(x, y, out)
torch.cuda.synchronize()
assert torch.equal(out, x * SCALE + y)
print("RESULT " + json.dumps({"digest": hashlib.sha256(out.cpu().numpy().tobytes()).hexdigest()}))
"""

# The same kernel through a KernelCache: it prints whether the kernel was loaded or compiled.
_COMPILE_LINE = 'compiled = cute.compile(axpy, *fake, stream, options="--enable-tvm-ffi")'
assert _COMPILE_LINE in _CHILD
_KERNEL_CACHE_CHILD = _CHILD.replace(
    _COMPILE_LINE,
    """from tensorrt_llm._torch.cute_dsl_file_cache import KernelCache

cache = KernelCache("axpy", __file__)
compiled = cache.get(SCALE)
print("LOADED" if compiled is not None else "COMPILED")
if compiled is None:
    compiled = cache[SCALE] = cute.compile(axpy, *fake, stream, options="--enable-tvm-ffi")""",
)

_OUTCOME = re.compile(r"\[cute_dsl_file_cache\] (hit|miss) \S*axpy")
_RESULT = re.compile(r"^RESULT (.*)$", re.MULTILINE)


def _start(script, cache_dir, scale=3.0):
    """Start a child running the kernel with ``scale``; ``cache_dir=None`` turns the cache off."""
    env = dict(os.environ, TLLM_LOG_LEVEL="DEBUG")
    # TRTLLM_KERNEL_CACHE_DIR would set the child's TRTLLM_CUTE_DSL_CACHE_DIR too.
    env.pop("TRTLLM_KERNEL_CACHE_DIR", None)
    env.pop("TRTLLM_CUTE_DSL_CACHE_DIR", None)
    if cache_dir is not None:
        env["TRTLLM_CUTE_DSL_CACHE_DIR"] = str(cache_dir)
    return subprocess.Popen(
        [sys.executable, str(script), str(scale)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _run(script, *cases):
    """Each child's cache outcomes for the kernel, its output digest, and its output."""
    procs = []
    outs = {}
    try:
        for case in cases:
            procs.append(_start(script, *case))
        for proc in procs:
            try:
                outs[proc] = proc.communicate(timeout=900)[0]
            except subprocess.TimeoutExpired:
                proc.kill()
                raise AssertionError(f"child timed out:\n{proc.communicate()[0][-6000:]}") from None
    finally:
        # A child left running would keep its GPU memory after the test.
        for proc in procs:
            if proc not in outs and proc.poll() is None:
                proc.kill()
                proc.communicate()
    results = []
    for proc in procs:
        out = outs[proc]
        assert proc.returncode == 0, out[-6000:]
        result = _RESULT.search(out)
        assert result, out[-6000:]
        results.append((_OUTCOME.findall(out), json.loads(result.group(1))["digest"], out))
    return results


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="needs the CuTe DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cute_compile_reused_across_processes(tmp_path):
    script = tmp_path / "axpy.py"
    script.write_text(_CHILD)
    cache = tmp_path / "cache"

    # Two processes race on the empty cache while a third runs without it.
    *cold, stock = _run(script, (cache,), (cache,), (None,))
    for outcomes, _, out in cold:
        assert outcomes in (["miss"], ["hit"]), out[-6000:]
    assert any(outcomes == ["miss"] for outcomes, _, _ in cold), cold[0][2][-6000:]
    assert stock[0] == [], stock[2][-6000:]
    entries = list(cache.glob("*.mlir"))
    assert len(entries) == 1, entries

    # A later process loads the stored compile; a changed kernel compiles and stores its own.
    warm, changed = _run(script, (cache,), (cache, 4.0))
    assert warm[0] == ["hit"], warm[2][-6000:]
    assert changed[0] == ["miss"], changed[2][-6000:]
    assert changed[1] != stock[1]

    # A broken entry is compiled again and replaced, and the next process loads the new one.
    data = entries[0].read_bytes()
    entries[0].write_bytes(data[: len(data) // 2])
    (repaired,) = _run(script, (cache,))
    assert repaired[0] == ["miss"], repaired[2][-6000:]
    assert f"entry {entries[0].name} unusable" in repaired[2], repaired[2][-6000:]
    (reloaded,) = _run(script, (cache,))
    assert reloaded[0] == ["hit"], reloaded[2][-6000:]

    assert {digest for _, digest, _ in [*cold, warm, repaired, reloaded]} == {stock[1]}
    # Only whole entries are left behind: the kernel's and the changed kernel's.
    names = [p.name for p in cache.glob("*.mlir")]
    assert {p.name for p in cache.iterdir()} == set(names) | {f".{name}.lock" for name in names}
    assert len(names) == 2, names
    assert all(re.fullmatch(r"cute_dsl_[0-9a-f]{64}\.mlir", name) for name in names), names


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="needs the CuTe DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernel_cache_loads_stored_kernels(tmp_path):
    script = tmp_path / "axpy_kernel_cache.py"
    script.write_text(_KERNEL_CACHE_CHILD)
    cache = tmp_path / "cache"

    cold = _run(script, (cache,), (cache,))
    (warm,) = _run(script, (cache,))
    assert any("COMPILED" in result[2] for result in cold)
    assert "LOADED" in warm[2] and warm[0] == [], warm[2][-6000:]
    assert {result[1] for result in cold} == {warm[1]}

    # A broken entry is compiled again and replaced, and the next process loads the new one.
    (obj,) = (cache / "kernels").glob("*.o")
    assert set(obj.parent.iterdir()) == {
        obj,
        obj.with_suffix(".json"),
        obj.with_name(f".{obj.name}.lock"),
    }
    obj.write_bytes(b"broken")
    (repaired,) = _run(script, (cache,))
    assert "COMPILED" in repaired[2], repaired[2][-6000:]
    assert f"entry {obj.stem} unusable" in repaired[2], repaired[2][-6000:]
    (reloaded,) = _run(script, (cache,))
    assert "LOADED" in reloaded[2], reloaded[2][-6000:]
    assert repaired[1] == reloaded[1] == warm[1]


@pytest.mark.cpu_only
def test_mlir_rechecks_after_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "k.mlir")
    misses = threading.Barrier(2, timeout=10)
    kernel = Mock(ir_module=b"compiled")
    compile_fn = Mock(return_value=kernel)
    store = Mock(return_value=(0.0, 0.0))
    monkeypatch.setattr(file_cache, "_store", store)

    def worker() -> tuple[str, object]:
        first = True

        def load(entry: str) -> Mock | None:
            nonlocal first
            if first:
                first = False
                misses.wait()
                return None
            return kernel if store.called else None

        return file_cache._compile_with_cache(path, load, compile_fn, [])

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker) for _ in range(2)]
        results = [future.result(timeout=15) for future in futures]
    assert sorted(outcome for outcome, _ in results) == ["hit", "miss"]
    assert all(fn is kernel for _, fn in results)
    compile_fn.assert_called_once_with()
    store.assert_called_once_with(path, kernel.ir_module)


@pytest.mark.cpu_only
def test_mlir_timeout_keeps_result_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "k.mlir")
    monkeypatch.setattr(file_cache, "_LOCK_WAIT_SECONDS", 0.0)
    store, compile_fn = Mock(), Mock()
    monkeypatch.setattr(file_cache, "_store", store)
    with file_cache._entry_lock(path) as status:
        assert status is file_cache._Lock.HELD
        outcome, fn = file_cache._compile_with_cache(path, lambda _: None, compile_fn, [])
    assert outcome == "miss" and fn is compile_fn.return_value
    compile_fn.assert_called_once_with()
    store.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("late_success", [False, True])
def test_lock_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late_success: bool) -> None:
    import fcntl

    # Resume late after sleeping, or cross the deadline during the successful retry.
    clock = Mock()
    clock.monotonic.side_effect = [0, 0, 4, 6] if late_success else [0, 0, 6]
    monkeypatch.setattr(file_cache, "time", clock)
    flock = Mock(side_effect=[BlockingIOError(), None])
    monkeypatch.setattr(fcntl, "flock", flock)
    close = Mock(wraps=file_cache._close_lock)
    monkeypatch.setattr(file_cache, "_close_lock", close)
    with file_cache._entry_lock(str(tmp_path / "entry")) as status:
        assert status is file_cache._Lock.TIMEOUT
        close.assert_called_once_with(flock.call_args.args[0])
    assert flock.call_count == (2 if late_success else 1)


@pytest.mark.cpu_only
def test_entry_lock_close_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    close = os.close

    def fail_close(fd: int) -> None:
        close(fd)
        raise OSError("close failed")

    path = str(tmp_path / "k.o")
    with monkeypatch.context() as patch:
        patch.setattr(os, "close", fail_close)
        with file_cache._entry_lock(path) as status:
            assert status is file_cache._Lock.HELD
        with pytest.raises(ValueError, match="compile failed"):
            with file_cache._entry_lock(path) as status:
                assert status is file_cache._Lock.HELD
                raise ValueError("compile failed")


@pytest.mark.cpu_only
def test_mlir_lock_is_private(tmp_path: Path) -> None:
    # A group-write mode bit can reflect the ACL mask alone.
    tmp_path.chmod(0o770)
    lock = tmp_path / ".k.mlir.lock"
    with file_cache._entry_lock(str(tmp_path / "k.mlir")) as status:
        assert status is file_cache._Lock.HELD
        assert stat.S_IMODE(lock.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [lock]


@pytest.mark.cpu_only
def test_mlir_stores_without_lock_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "k.mlir")
    monkeypatch.setattr(file_cache, "_open_entry_lock", Mock(side_effect=PermissionError()))
    load, compile_fn = Mock(return_value=None), Mock()
    store = Mock(return_value=(0.0, 0.0))
    monkeypatch.setattr(file_cache, "_store", store)

    outcome, fn = file_cache._compile_with_cache(path, load, compile_fn, [])
    assert outcome == "miss" and fn is compile_fn.return_value
    load.assert_called_once_with(path)
    compile_fn.assert_called_once_with()
    store.assert_called_once_with(path, fn.ir_module)


@pytest.mark.cpu_only
def test_kernel_cache_rejects_untrusted_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "kernels"
    directory.mkdir()
    directory.chmod(0o777)
    obj = directory / "k.o"
    paths = ("k", str(obj), str(directory / "k.json"))
    kernels = file_cache.KernelCache("owner", __file__)
    monkeypatch.setattr(kernels, "_paths", lambda key: paths)
    load, export = Mock(), Mock()
    monkeypatch.setattr(file_cache, "_load_kernel", load)
    monkeypatch.setattr(file_cache, "_export_kernel", export)

    obj.touch()
    assert kernels.get(0) is None
    load.assert_not_called()

    # An existing object would bypass the export guard.
    obj.unlink()
    kernel = object()
    kernels[0] = kernel
    assert kernels[0] is kernel
    export.assert_not_called()
    assert not list(directory.iterdir())


@pytest.mark.cpu_only
@pytest.mark.parametrize("error", [errno.EROFS, errno.ENOLCK])
def test_kernel_cache_requires_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    import fcntl

    obj, meta = tmp_path / "k.o", tmp_path / "k.json"
    obj.touch()
    kernels = file_cache.KernelCache("owner", __file__)
    monkeypatch.setattr(kernels, "_paths", lambda key: ("k", str(obj), str(meta)))
    load, export = Mock(), Mock()
    monkeypatch.setattr(file_cache, "_load_kernel", load)
    monkeypatch.setattr(file_cache, "_export_kernel", export)
    with monkeypatch.context() as patch:
        fail = Mock(side_effect=OSError(error, os.strerror(error)))
        if error == errno.EROFS:
            patch.setattr(file_cache, "_open_entry_lock", fail)
        else:
            patch.setattr(fcntl, "flock", fail)
        assert kernels.get(0) is None
        fail.assert_called_once()
        load.assert_not_called()
        obj.unlink()
        kernels[0] = object()
        export.assert_not_called()

    # An empty readable lock restores access without invalidating the kernel.
    kernels.clear()
    obj.touch()
    (tmp_path / ".k.o.lock").touch(mode=0o400)
    assert kernels[0] is load.return_value
    load.assert_called_once_with(str(obj), "k", str(meta))


@pytest.mark.cpu_only
def test_kernel_cache_exports_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    misses = threading.Barrier(2, timeout=10)
    lock = file_cache._entry_lock
    obj, meta = str(tmp_path / "k.o"), str(tmp_path / "k.json")
    kernel = Mock()
    kernel.dump_to_object.return_value = b"compiled"

    def after_miss(path: str) -> AbstractContextManager[file_cache._Lock]:
        misses.wait()
        return lock(path)

    def publish() -> None:
        kernels = file_cache.KernelCache("owner", __file__)
        kernels[0] = kernel

    monkeypatch.setattr(file_cache.KernelCache, "_paths", lambda self, key: ("k", obj, meta))
    monkeypatch.setattr(file_cache, "_entry_lock", after_miss)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish) for _ in range(2)]
        for future in futures:
            future.result(timeout=15)
    kernel.dump_to_object.assert_called_once_with("k")
    assert Path(obj).read_bytes() == b"compiled"


@pytest.mark.cpu_only
def test_kernel_cache_reader_waits_for_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    obj, meta = tmp_path / "k.o", tmp_path / "k.json"
    obj.write_bytes(b"old")
    writer = file_cache.KernelCache("owner", __file__)
    reader = file_cache.KernelCache("owner", __file__)
    for kernels in (writer, reader):
        monkeypatch.setattr(kernels, "_paths", lambda key: ("k", str(obj), str(meta)))
    writer._unusable.add(str(obj))
    published, waiting = threading.Event(), threading.Event()

    def pause_after_metadata(part: str) -> None:
        published.set()
        assert waiting.wait(timeout=10)

    # _export_kernel calls _fsync between the metadata and object renames.
    monkeypatch.setattr(_jit_share, "_fsync", pause_after_metadata)
    clock = Mock(wraps=time)
    monkeypatch.setattr(file_cache, "time", clock)
    load = Mock(side_effect=lambda *_: (json.loads(meta.read_text())["tvm_ffi"], obj.read_bytes()))
    monkeypatch.setattr(file_cache, "_load_kernel", load)
    kernel = Mock()
    kernel.dump_to_object.return_value = b"new"
    with ThreadPoolExecutor(max_workers=1) as pool:
        export = pool.submit(writer.__setitem__, 0, kernel)

        def finish_export(delay: float) -> None:
            waiting.set()
            export.result(timeout=10)

        clock.sleep.side_effect = finish_export
        try:
            assert published.wait(timeout=10)
            assert meta.exists() and obj.read_bytes() == b"old"
            assert reader[0] == (False, b"new")
            assert clock.sleep.called
        finally:
            waiting.set()
    load.assert_called_once()


@pytest.mark.cpu_only
def test_kernel_cache_lock_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_cache, "_LOCK_WAIT_SECONDS", 0.0)
    kernels = file_cache.KernelCache("owner", __file__)
    obj, meta = str(tmp_path / "k.o"), str(tmp_path / "k.json")
    monkeypatch.setattr(kernels, "_paths", lambda key: ("k", obj, meta))
    load, export = Mock(), Mock()
    monkeypatch.setattr(file_cache, "_load_kernel", load)
    monkeypatch.setattr(file_cache, "_export_kernel", export)

    # A reader excludes writers. A timed-out writer keeps the kernel in memory only.
    with file_cache._entry_lock(obj, shared=True) as status:
        assert status is file_cache._Lock.HELD
        kernel = object()
        kernels[0] = kernel
        assert kernels[0] is kernel
        export.assert_not_called()

    # A reader that times out can retry the same entry after the writer exits.
    kernels.clear()
    Path(obj).touch()
    with file_cache._entry_lock(obj) as status:
        assert status is file_cache._Lock.HELD
        assert kernels.get(0) is None
        load.assert_not_called()
    (tmp_path / ".k.o.lock").chmod(0o400)
    with file_cache._entry_lock(obj, shared=True) as status:
        assert status is file_cache._Lock.HELD
        assert kernels[0] is load.return_value
        load.assert_called_once_with(obj, "k", meta)


def test_kernel_cache_skips_requested_outputs(monkeypatch, tmp_path):
    from tensorrt_llm._torch import cute_dsl_file_cache

    for name in [k for k in os.environ if k.startswith("CUTE_DSL_")]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(cute_dsl_file_cache, "_kernel_root", str(tmp_path))
    monkeypatch.setattr(cute_dsl_file_cache, "_cute_identity", lambda: "identity")
    cache = cute_dsl_file_cache.KernelCache("owner", __file__)

    # Compile options that write files, spelled out or abbreviated, are never kept.
    assert cache._paths(("--enable-tvm-ffi",)) is not None
    for options in ("--keep-ptx", "--keep-cubin --dump-dir d", "--dump=d", "--flatten-locs=x.json"):
        assert cache._paths((options,)) is None, options

    # So are settings that ask for compile outputs or no caching, unless they are off.
    for name, value in (
        ("CUTE_DSL_KEEP", "ptx"),
        ("CUTE_DSL_KEEP_PTX", "On"),
        ("CUTE_DSL_NO_CACHE", "1"),
    ):
        monkeypatch.setenv(name, value)
        assert cache._paths(("",)) is None, name
        monkeypatch.delenv(name)
    for value in ("0", "false", " OFF "):
        monkeypatch.setenv("CUTE_DSL_DISABLE_FILE_CACHING", value)
        assert cache._paths(("",)) is not None, value
