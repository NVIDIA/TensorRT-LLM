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
"""Unit tests for releasing torch inductor's compile-worker pools after warmup (TRTLLM_RELEASE_COMPILE_WORKERS).

Runs without torch and without the tensorrt_llm package: the module is loaded from its file, /proc is a fake tree in a
temporary directory, and torch's inductor modules are stand-ins handed to the function. Also runs under plain
`python -m unittest`.
"""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:  # plain unittest
    pytest = None

_MODULE_PATH = (
    Path(__file__).resolve().parents[4]
    / "tensorrt_llm"
    / "_torch"
    / "pyexecutor"
    / "compile_worker_release.py"
)
_spec = importlib.util.spec_from_file_location("_compile_worker_release_under_test", _MODULE_PATH)
cwr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cwr
_spec.loader.exec_module(cwr)

KIB = 1024
GIB = 1 << 30
ME = os.getpid()
POOL_CMD = (
    "/usr/bin/python3\0/usr/local/lib/python3.12/dist-packages/torch/_inductor/compile_worker/__main__.py\0"
    "--pickler=torch._inductor.compile_worker.subproc_pool.SubprocPickler\0--kind=fork\0--workers=32\0"
)


class FakeProc:
    """A /proc tree with just the files the module reads."""

    def __init__(self, root):
        self.root = Path(root)

    def add(self, pid, ppid, cmdline, comm="python3", pss_kib=None, rss_kib=None):
        d = self.root / str(pid)
        d.mkdir(parents=True)
        (d / "stat").write_text(f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1 4194560\n")
        (d / "cmdline").write_bytes(cmdline.encode())
        if pss_kib is not None:
            (d / "smaps_rollup").write_text(
                f"00400000-ffff [rollup]\nRss:  {pss_kib + 10} kB\nPss:  {pss_kib} kB\nPss_Anon: {pss_kib} kB\n"
            )
        if rss_kib is not None:
            (d / "status").write_text(f"Name:\t{comm}\nVmRSS:\t{rss_kib} kB\n")

    def remove(self, pid):
        d = self.root / str(pid)
        for f in d.iterdir():
            f.unlink()
        d.rmdir()


class FakeInductor:
    """torch._inductor.config and torch._inductor.async_compile, recording calls."""

    def __init__(self, proc=None, exiting=(), threads=32, has_shutdown=True, shutdown_error=None):
        self.calls = []
        self.config = types.SimpleNamespace(compile_threads=threads)
        self.async_compile = types.SimpleNamespace()
        if has_shutdown:

            def shutdown():
                self.calls.append("shutdown")
                if shutdown_error is not None:
                    raise shutdown_error
                for pid in exiting:
                    proc.remove(pid)

            self.async_compile.shutdown_compile_workers = shutdown
        self.imported = []

    def importer(self, name):
        self.imported.append(name)
        if name == "torch._inductor.config":
            return self.config
        if name == "torch._inductor.async_compile":
            return self.async_compile
        raise ImportError(name)


class CompileWorkerReleaseTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.proc = FakeProc(self._tmp.name)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("TRTLLM_RELEASE_COMPILE_WORKERS")
        }
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def _standard_tree(self):
        # Two pools of this process (one with smaps_rollup, one with only status), one pool of another process,
        # and a non-pool child.
        self.proc.add(1001, ME, POOL_CMD, pss_kib=3 * 1024 * 1024, rss_kib=3_600_000)
        self.proc.add(1002, ME, POOL_CMD, rss_kib=2 * 1024 * 1024)
        self.proc.add(1003, ME + 1, POOL_CMD, pss_kib=1024)
        self.proc.add(1004, ME, "python3\0-m\0tensorrt_llm.llmapi.mgmn_leader_node\0", pss_kib=1024)

    def test_off_by_default_does_nothing(self):
        fake = FakeInductor()
        self.assertIsNone(
            cwr.release_compile_workers(proc_root=self._tmp.name, importer=fake.importer)
        )
        self.assertEqual(fake.imported, [])
        self.assertEqual(fake.calls, [])
        self.assertEqual(fake.config.compile_threads, 32)

    def test_only_exact_one_enables(self):
        for value in ("0", "true", "yes", ""):
            with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: value}):
                self.assertFalse(cwr.release_compile_workers_enabled())
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            self.assertTrue(cwr.release_compile_workers_enabled())

    def test_finds_only_this_process_pools(self):
        self._standard_tree()
        pools = cwr.compile_worker_pools(parent_pid=ME, proc_root=self._tmp.name)
        self.assertEqual(pools, {1001: 3 * GIB, 1002: 2 * GIB})

    def test_comm_with_spaces_and_parens(self):
        self.proc.add(2001, ME, POOL_CMD, comm="py (worker) 1", pss_kib=KIB)
        self.assertEqual(
            cwr.compile_worker_pools(parent_pid=ME, proc_root=self._tmp.name), {2001: KIB * KIB}
        )

    def test_release_shuts_down_and_pins_threads(self):
        self._standard_tree()
        fake = FakeInductor(proc=self.proc, exiting=(1001, 1002))
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            result = cwr.release_compile_workers(
                rank=3, proc_root=self._tmp.name, importer=fake.importer
            )
        self.assertEqual(fake.calls, ["shutdown"])
        self.assertTrue(result.shutdown_called)
        self.assertIsNone(result.skipped)
        self.assertEqual(sorted(result.pools_before), [1001, 1002])
        self.assertEqual(result.pools_after, [])
        self.assertEqual(result.released_bytes, 5 * GIB)
        self.assertEqual((result.threads_before, result.threads_after), (32, 1))
        self.assertEqual(fake.config.compile_threads, 1)

    def test_pool_that_survives_is_not_counted(self):
        self._standard_tree()
        fake = FakeInductor(proc=self.proc, exiting=(1002,))
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            result = cwr.release_compile_workers(proc_root=self._tmp.name, importer=fake.importer)
        self.assertEqual(result.pools_after, [1001])
        self.assertEqual(result.released_bytes, 2 * GIB)

    def test_keep_threads(self):
        self._standard_tree()
        fake = FakeInductor(proc=self.proc, exiting=(1001, 1002))
        env = {cwr.RELEASE_COMPILE_WORKERS_ENV: "1", cwr.KEEP_THREADS_ENV: "1"}
        with mock.patch.dict(os.environ, env):
            result = cwr.release_compile_workers(proc_root=self._tmp.name, importer=fake.importer)
        self.assertTrue(result.shutdown_called)
        self.assertEqual(fake.config.compile_threads, 32)
        self.assertEqual(result.threads_after, 32)

    def test_no_pool_is_fine(self):
        fake = FakeInductor(proc=self.proc)
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            result = cwr.release_compile_workers(proc_root=self._tmp.name, importer=fake.importer)
        self.assertTrue(result.shutdown_called)
        self.assertEqual(result.pools_before, {})
        self.assertEqual(result.released_bytes, 0)

    def test_torch_without_shutdown_api(self):
        self._standard_tree()
        fake = FakeInductor(proc=self.proc, has_shutdown=False)
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            result = cwr.release_compile_workers(proc_root=self._tmp.name, importer=fake.importer)
        self.assertFalse(result.shutdown_called)
        self.assertIn("shutdown_compile_workers", result.skipped)
        self.assertEqual(fake.config.compile_threads, 32)

    def test_inductor_not_importable(self):
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):

            def importer(name):
                raise ImportError(name)

            result = cwr.release_compile_workers(proc_root=self._tmp.name, importer=importer)
        self.assertFalse(result.shutdown_called)
        self.assertIn("not importable", result.skipped)

    def test_shutdown_error_is_not_fatal(self):
        self._standard_tree()
        fake = FakeInductor(proc=self.proc, shutdown_error=RuntimeError("pipe closed"))
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            result = cwr.release_compile_workers(proc_root=self._tmp.name, importer=fake.importer)
        self.assertIn("pipe closed", result.skipped)
        self.assertEqual(fake.config.compile_threads, 32)

    def test_missing_proc_root(self):
        fake = FakeInductor()
        with mock.patch.dict(os.environ, {cwr.RELEASE_COMPILE_WORKERS_ENV: "1"}):
            result = cwr.release_compile_workers(
                proc_root=os.path.join(self._tmp.name, "nope"), importer=fake.importer
            )
        self.assertTrue(result.shutdown_called)
        self.assertEqual(result.pools_before, {})

    def test_creator_calls_release_before_start_worker(self):
        # The hook sits after the final PyExecutor (whose __init__ ran warmup) and before the worker loop starts.
        src = (_MODULE_PATH.parent / "py_executor_creator.py").read_text()
        call = src.index("compile_worker_release.release_compile_workers(rank=mapping.rank)")
        self.assertLess(src.rindex("create_py_executor_instance(", 0, call), call)
        self.assertLess(call, src.index("py_executor.start_worker()", call))
        self.assertIn("from . import compile_worker_release", src)


if __name__ == "__main__":
    unittest.main()
