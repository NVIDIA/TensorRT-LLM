# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reuse one child for adjacent compatible serial entries."""

import faulthandler
import gc
import json
import logging
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
from unittest.mock import patch

import pytest

_ROOT = "unittest/_torch/visual_gen/"
_GROUPS = {
    1: ({"test_cosmos3_action.py", "test_cosmos3_step_precision_component.py"},),
    2: (
        {"test_parallel_attention.py", "test_parallel_conv.py", "test_parallel_group_norm.py"},
        {"test_wan_token_sharded_tp.py", "test_wan_tp.py"},
    ),
    4: ({"test_ulysses_attention.py", "test_visual_gen_mapping.py"},),
}


def _group(case: str, gpus: int) -> set[str] | None:
    root = _ROOT if gpus == 1 else _ROOT + "multi_gpu/"
    if not case.startswith(root):
        return None
    try:
        args = shlex.split(case[len(root) :])
    except ValueError:
        # Leave errors in the next selector for its own bridge invocation.
        return None
    if len(args) != 1 and not (gpus > 1 and len(args) == 3 and args[1] in ("-k", "-m")):
        return None
    return next((group for group in _GROUPS.get(gpus, ()) if args[0] in group), None)


KEY = pytest.StashKey()
ERROR = int(pytest.ExitCode.INTERNAL_ERROR)


def _compatible(item, gpus, workers):
    if not isinstance(item, pytest.Function) or item.originalname != "test_unittests_v2":
        return None
    name = item.callspec.params["case"]
    if workers(name) != 1 or any(
        item.get_closest_marker(m) for m in ("skip", "skipif", "xfail", "timeout", "isolation")
    ):
        return None
    return _group(name, gpus)


class Worker:
    """Send each entry only when its own outer pytest timer is running."""

    proc = None
    expected = None

    def pytest_runtest_setup(self, item):
        if self.proc and self.expected is not item:
            self.close()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        if self.proc and (report.failed or (report.skipped and item is self.expected)):
            self.close()
        return report

    def close(self, *, abort=False):
        proc = self.proc
        if not proc:
            return 0
        try:
            self.sock.close()
            if abort:
                proc.terminate()
            try:
                return proc.wait(timeout=2 if abort else 15)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            self.proc = self.expected = None
            self.cleanup_process_tree(proc, has_session=True)

    def call(self, request, gpus, workers, venv, cmd, cwd, env):
        items, here = request.session.items, request.node
        index = items.index(here) + 1
        nxt = items[index] if index < len(items) else None
        group = _compatible(here, gpus, workers)
        if self.proc and (self.proc.poll() is not None or self.expected is not here or not group):
            self.close()
        if not self.proc:
            self.seen = set()
        self.seen.add(here.callspec.params["case"].split()[0])
        if not (
            group
            and _compatible(nxt, gpus, workers) is group
            and nxt.callspec.params["case"].split()[0] not in self.seen
        ):
            nxt = None
        if not self.proc:
            if not nxt:
                venv.run_cmd(cmd, cwd=cwd, env=env)
                return 0
            from defs.trt_test_alternative import cleanup_process_tree

            self.cleanup_process_tree = cleanup_process_tree
            self.sock, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
            with child:
                fd = child.fileno()
                self.proc = venv.run_cmd(
                    ["-u", "-m", __name__, str(fd), str(os.getpid())],
                    cwd=cwd,
                    env=env,
                    caller=subprocess.Popen,
                    start_new_session=True,
                    pass_fds=(fd,),
                )
        self.expected = nxt
        try:
            job_env = dict(env)
            for key in ("PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS"):
                if key in os.environ:
                    job_env[key] = os.environ[key]
            data = json.dumps([cmd[2:], job_env, bool(nxt)]).encode()
            socket.send_fds(self.sock, [data], [1, 2])
            response = self.sock.recv(256)
            if not response:
                return self.close() or ERROR
            code, reuse = json.loads(response)
            if not reuse:
                return self.close() or code
            return code
        except OSError:
            return self.close(abort=True) or ERROR
        except BaseException:
            self.close(abort=True)
            raise


def run(request, stage, workers, venv, cmd, cwd, env):
    match = re.fullmatch(r"DGX_B200(?:-([24])_GPUs)?-PyTorch-\d+", stage or "")
    if (
        not match
        or not sys.platform.startswith("linux")
        or hasattr(request.config, "workerinput")
        or os.environ.get("CBTS_COVERAGE_CONFIG")
        or os.environ.get("LLM_TEST_PARALLEL_OVERRIDE")
    ):
        venv.run_cmd(cmd, cwd=cwd, env=env)
        return 0
    session = request.session
    if KEY not in session.stash:
        session.stash[KEY] = worker = Worker()
        request.config.pluginmanager.register(worker)
        session.addfinalizer(lambda: request.config.pluginmanager.unregister(worker))
        session.addfinalizer(worker.close)
    return session.stash[KEY].call(request, int(match[1] or 1), workers, venv, cmd, cwd, env)


def clean():
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.distributed.is_initialized():
            return False
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
            if any(
                torch.cuda.memory_allocated(i) > 1024**2 for i in range(torch.cuda.device_count())
            ):
                return False
    if "JENKINS_HOME" in os.environ:
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                return all(
                    pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).used
                    <= 1024**3
                    for i in range(pynvml.nvmlDeviceGetCount())
                )
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            return False
    return True


def serve(sock):
    """Run one session per request, replying only after its cleanup checks."""
    from test_common import session_prefetcher as pf
    from test_common import session_prefetcher_hooks as hooks

    sock.set_inheritable(False)
    original = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}
    cwd = os.getcwd()
    inherited = set(os.environ.get("PYTHONPATH", "").split(os.pathsep))
    base_path = [entry for entry in sys.path if entry not in inherited]
    while True:
        data, fds, flags, _ = socket.recv_fds(sock, 131072, 2, socket.MSG_CMSG_CLOEXEC)
        if not data:
            return
        if len(fds) != 2 or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            raise RuntimeError("incomplete request")
        for n, fd in enumerate(fds, 1):
            os.dup2(fd, n)
            os.close(fd)
        args, env, again = json.loads(data)
        path = env["PYTHONPATH"].split(os.pathsep) + base_path
        prefetch = pf.SessionPrefetcher()
        with (
            patch.object(pf, "PREFETCHER", prefetch),
            patch.object(hooks, "PREFETCHER", prefetch),
            patch.dict(os.environ, env),
            patch.object(sys, "path", path),
            patch.object(sys, "argv", ["pytest", *args]),
        ):
            try:
                code = int(pytest.main(args))
            finally:
                for sig, prev in original.items():
                    faulthandler.unregister(sig)
                    signal.signal(sig, prev)
                os.chdir(cwd)
                for h in logging.getLogger("TRT-LLM").handlers:
                    if isinstance(h, logging.StreamHandler) and getattr(h.stream, "closed", False):
                        h.stream = sys.stdout
            reuse = again and code == 0 and not prefetch._patched and clean()
        sys.stdout.flush()
        sys.stderr.flush()
        sock.send(json.dumps([code, reuse]).encode())
        if not reuse:
            return


if __name__ == "__main__":
    import ctypes

    # An outer timeout may kill pytest while the worker is inside a GPU test.
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_PDEATHSIG = 1
    parent_pid = int(sys.argv[2])
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent_pid:
        sys.exit(1)
    serve(socket.socket(fileno=int(sys.argv[1])))
