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
"""Isolated subprocess + POSIX SHM ring relay for Rank-0 postproc queues.

Spawns ``shm_postproc_relay_child.py`` in its own OS process and GIL, backed by
``tensorrt_llm.bindings.internal.r0_nogil``'s lock-free POSIX ``/dev/shm`` ring
(``nb::gil_scoped_release`` + Linux futex). The ``/dev/shm`` directory entry is
unlinked immediately after the child attaches so abnormal termination (including
``SIGKILL``) never leaves orphaned shared-memory files behind.
"""

from __future__ import annotations

import atexit
import itertools
import json
import os
import pickle  # nosec B403
import selectors
import subprocess  # nosec B404
import sys
import threading
import weakref
from pathlib import Path
from typing import Any

from tensorrt_llm.logger import logger

_MPI_ENV_PREFIXES = (
    "OMPI_",
    "PMIX_",
    "PMI_",
    "MPI_",
    "I_MPI_",
    "HYDRA_",
    "SLURM_",
    "UCX_",
    "PRTE_",
    "TLLM_SPAWN_PROXY_PROCESS",
)

KIND_PACKED_NO_FP = 0
KIND_RAW_ZMQ_WIRE = 1
KIND_QUIT_WID = 3
KIND_SHUTDOWN_ALL = 4

_SHM_SEQ = itertools.count(1)
_EXT_LOCK = threading.Lock()
_EXT_SENTINEL = object()
_EXT_MOD: Any = _EXT_SENTINEL
_LIVE_ALIVE_WFD_LOCK = threading.Lock()
_LIVE_ALIVE_WFD_BOXES: list[list[int | None]] = []


def _before_fork_alive_wfds() -> None:
    _LIVE_ALIVE_WFD_LOCK.acquire()


def _after_fork_parent_alive_wfds() -> None:
    _LIVE_ALIVE_WFD_LOCK.release()


def _close_alive_wfds_after_fork() -> None:
    """Close inherited relay parent-liveness write FDs in forked children.

    Without this hook, forked PostprocWorkers inherit ``alive_wfd`` and hold the
    pipe open even if Rank 0 dies with SIGKILL, preventing EOF in the relay child.
    """
    try:
        for box in list(_LIVE_ALIVE_WFD_BOXES):
            fd = box[0]
            if fd is not None:
                box[0] = None
                try:
                    os.close(fd)
                except OSError:
                    pass
        _LIVE_ALIVE_WFD_BOXES.clear()
    finally:
        _LIVE_ALIVE_WFD_LOCK.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork_alive_wfds,
        after_in_parent=_after_fork_parent_alive_wfds,
        after_in_child=_close_alive_wfds_after_fork,
    )


class PartialBatchPushError(RuntimeError):
    """Raised when ``send_packed_batch`` commits only a prefix of its items."""

    def __init__(self, committed: int, total: int) -> None:
        super().__init__(f"ShmPostprocRelay short batch write {committed}/{total}")
        self.committed = committed
        self.total = total


def load_r0_nogil() -> Any:
    """Return ``tensorrt_llm.bindings.internal.r0_nogil`` or ``None`` if unavailable."""
    global _EXT_MOD
    if _EXT_MOD is not _EXT_SENTINEL:
        return _EXT_MOD
    with _EXT_LOCK:
        if _EXT_MOD is not _EXT_SENTINEL:
            return _EXT_MOD
        try:
            from tensorrt_llm.bindings.internal import r0_nogil as mod
        except ImportError:
            _EXT_MOD = None
        else:
            _EXT_MOD = mod
        return _EXT_MOD


class ShmProxyQueue:
    """Drop-in proxy for ``FusedIpcQueue`` on Rank 0 backed by ``ShmPostprocRelay``."""

    def __init__(
        self,
        wid: int,
        address: tuple[str, bytes | None],
        relay: ShmPostprocRelay,
    ) -> None:
        self._wid = int(wid)
        self._address = address
        self._relay = relay

    @property
    def address(self) -> tuple[str, bytes | None]:
        return self._address

    def put(self, obj: Any) -> None:
        if obj is None:
            self._relay.send_quit(self._wid)
            return
        self._relay.send_generic(self._wid, obj)

    def put_packed(self, raw_rsps: bytes, first_params: list[Any] | None) -> None:
        self._relay.send_packed(self._wid, raw_rsps, first_params)

    def close(self) -> None:
        self._relay.close()


def _reap_child(proc: subprocess.Popen[bytes] | None) -> None:
    """Gracefully wait for, terminate, or kill and reap the relay child process."""
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass


def _finalize_relay(
    writer: Any,
    proc: subprocess.Popen[bytes] | None,
    alive_wfd_box: list[int | None],
    closed_box: list[bool],
) -> None:
    """Idempotent cleanup shared by ``close()``, ``weakref.finalize``, and ``atexit``."""
    if closed_box[0]:
        return
    closed_box[0] = True
    try:
        if writer is not None:
            writer.push_frame(0, KIND_SHUTDOWN_ALL, b"", None, 500)
            writer.close(unlink_shm=False)
    except Exception:
        pass
    with _LIVE_ALIVE_WFD_LOCK:
        wfd = alive_wfd_box[0]
        alive_wfd_box[0] = None
        if wfd is not None:
            try:
                os.close(wfd)
            except OSError:
                pass
            try:
                _LIVE_ALIVE_WFD_BOXES.remove(alive_wfd_box)
            except ValueError:
                pass
    _reap_child(proc)
    try:
        if writer is not None:
            writer.close(unlink_shm=True)
    except Exception:
        pass


class ShmPostprocRelay:
    """Manages a C++ POSIX SHM ring writer and an isolated ZMQ relay subprocess."""

    def __init__(
        self,
        num_workers: int,
        ppw_bind: tuple[str, bytes | None] | None = None,
        capacity_mb: int = 64,
        startup_timeout_s: float = 30.0,
    ) -> None:
        if num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {num_workers}")
        ext = load_r0_nogil()
        if ext is None:
            raise RuntimeError("tensorrt_llm.bindings.internal.r0_nogil is unavailable")
        self._ext = ext
        child_script = str(Path(__file__).resolve().parent / "shm_postproc_relay_child.py")
        self._shm_name = f"/trtllm_r0pp_{os.getpid()}_{next(_SHM_SEQ)}"
        self._writer = ext.ShmRingWriter(self._shm_name, int(capacity_mb) * 1024 * 1024)
        self._closed_box: list[bool] = [False]
        self._alive_wfd_box: list[int | None] = [None]
        self._push_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._finalizer: weakref.finalize | None = None

        bind_tcp = bool(
            ppw_bind is not None
            and isinstance(ppw_bind[0], str)
            and ppw_bind[0].startswith("tcp://")
        )

        ready_rfd = -1
        ready_wfd = -1
        alive_rfd = -1
        alive_wfd = -1
        try:
            ready_rfd, ready_wfd = os.pipe()
            alive_rfd, alive_wfd = os.pipe()
            self._alive_wfd_box[0] = alive_wfd
            with _LIVE_ALIVE_WFD_LOCK:
                _LIVE_ALIVE_WFD_BOXES.append(self._alive_wfd_box)
            os.set_inheritable(ready_wfd, True)
            os.set_inheritable(alive_rfd, True)

            clean_env = {k: v for k, v in os.environ.items() if not k.startswith(_MPI_ENV_PREFIXES)}
            clean_env["CUDA_VISIBLE_DEVICES"] = ""
            clean_env["TLLM_DISABLE_MPI"] = "1"
            clean_env["TRT_LLM_NO_LIB_INIT"] = "1"

            cfg = json.dumps(
                {
                    "shm_name": self._shm_name,
                    "num_workers": int(num_workers),
                    "bind_tcp": bind_tcp,
                    "use_hmac": True,
                    "ready_fd": ready_wfd,
                    "parent_alive_fd": alive_rfd,
                }
            )
            self._proc = subprocess.Popen(
                [sys.executable, "-u", child_script, cfg],
                pass_fds=(ready_wfd, alive_rfd),
                env=clean_env,
                close_fds=True,
            )
        except Exception:
            if ready_rfd >= 0:
                try:
                    os.close(ready_rfd)
                except OSError:
                    pass
                ready_rfd = -1
            if ready_wfd >= 0:
                try:
                    os.close(ready_wfd)
                except OSError:
                    pass
                ready_wfd = -1
            if alive_rfd >= 0:
                try:
                    os.close(alive_rfd)
                except OSError:
                    pass
                alive_rfd = -1
            self.close()
            raise
        finally:
            if ready_wfd >= 0:
                try:
                    os.close(ready_wfd)
                except OSError:
                    pass
            if alive_rfd >= 0:
                try:
                    os.close(alive_rfd)
                except OSError:
                    pass

        try:
            line = self._read_ready_line(ready_rfd, startup_timeout_s)
            if not line:
                rc = self._proc.poll()
                raise RuntimeError(f"shm_postproc_relay_child exited early (rc={rc})")
            msg = json.loads(line.decode("utf-8"))
            if msg.get("status") != "OK":
                raise RuntimeError(f"shm_postproc_relay_child error: {msg}")
            # Both endpoints have now mapped the SHM segment; unlink the /dev/shm name
            # immediately so abnormal exit (including SIGKILL) leaves zero leaked files.
            self._writer.unlink_shm()
            self.addresses: list[tuple[str, bytes | None]] = [
                (ep, bytes.fromhex(hk) if hk is not None else None) for ep, hk in msg["addrs"]
            ]
        except Exception:
            self.close()
            raise

        self._finalizer = weakref.finalize(
            self,
            _finalize_relay,
            self._writer,
            self._proc,
            self._alive_wfd_box,
            self._closed_box,
        )
        atexit.register(self._finalizer)

        self.proxy_queues: list[ShmProxyQueue] = [
            ShmProxyQueue(i, addr, self) for i, addr in enumerate(self.addresses)
        ]

    @staticmethod
    def _read_ready_line(rfd: int, timeout_s: float) -> bytes:
        chunks: list[bytes] = []
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(rfd, selectors.EVENT_READ)
                while True:
                    events = sel.select(timeout=timeout_s)
                    if not events:
                        raise TimeoutError(f"shm_postproc_relay_child timed out after {timeout_s}s")
                    data = os.read(rfd, 4096)
                    if not data:
                        break
                    chunks.append(data)
                    if b"\n" in data:
                        break
        finally:
            try:
                os.close(rfd)
            except OSError:
                pass
        return b"".join(chunks).split(b"\n", 1)[0]

    @property
    def shm_name(self) -> str:
        return self._shm_name

    @property
    def child_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _ensure_alive(self) -> None:
        if self._closed_box[0]:
            raise RuntimeError("ShmPostprocRelay is closed")
        if self._proc is not None:
            rc = self._proc.poll()
            if rc is not None:
                raise RuntimeError(f"shm_postproc_relay_child exited unexpectedly (rc={rc})")

    def send_packed(self, wid: int, raw_rsps: bytes, first_params: list[Any] | None) -> None:
        self._ensure_alive()
        if first_params:
            from .postproc_worker import PackedPostprocDelivery

            wire = pickle.dumps(
                [PackedPostprocDelivery(raw_rsps, first_params)],
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            with self._push_lock:
                if not self._writer.push_frame(wid, KIND_RAW_ZMQ_WIRE, wire, None):
                    raise RuntimeError(f"ShmPostprocRelay push failed (wid={wid}, len={len(wire)})")
        else:
            with self._push_lock:
                if not self._writer.push_frame(wid, KIND_PACKED_NO_FP, raw_rsps, None):
                    raise RuntimeError(
                        f"ShmPostprocRelay push failed (wid={wid}, len={len(raw_rsps)})"
                    )

    def send_packed_batch(self, items: list[tuple[int, bytes]]) -> None:
        self._ensure_alive()
        with self._push_lock:
            pushed = self._writer.push_packed_batch(items)
            if pushed != len(items):
                raise PartialBatchPushError(pushed, len(items))

    def send_generic(self, wid: int, obj: Any) -> None:
        self._ensure_alive()
        batch = obj if isinstance(obj, list) else [obj]
        wire = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
        with self._push_lock:
            if not self._writer.push_frame(wid, KIND_RAW_ZMQ_WIRE, wire, None):
                raise RuntimeError(
                    f"ShmPostprocRelay generic push failed (wid={wid}, len={len(wire)})"
                )

    def send_quit(self, wid: int) -> bool:
        with self._push_lock:
            if self._closed_box[0]:
                return False
            if self._writer.push_frame(wid, KIND_QUIT_WID, b"", None, 5000):
                return True
            logger.warning(f"ShmPostprocRelay failed to deliver quit sentinel for worker {wid}")
            return False

    def close(self) -> None:
        if self._finalizer is not None:
            atexit.unregister(self._finalizer)
        with self._push_lock:
            _finalize_relay(self._writer, self._proc, self._alive_wfd_box, self._closed_box)
        if self._finalizer is not None:
            self._finalizer.detach()
        logger.debug(f"ShmPostprocRelay closed (shm={self._shm_name})")
