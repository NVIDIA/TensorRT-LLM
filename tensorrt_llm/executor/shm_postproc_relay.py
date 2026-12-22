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
"""Opt-in Rank-0 POSIX SHM ring relay for PostprocWorker IPC batches.

Offloads HMAC-SHA256 signing and local ``ipc://`` ZMQ PAIR delivery from Rank 0
into a dedicated subprocess so Rank 0's response thread only pickles and writes
into a lock-free ``/dev/shm`` ring (with the GIL released).
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import hmac
import json
import os
import pickle  # nosec B403
import selectors
import shutil
import subprocess  # nosec B404 - launches fixed relay child with sys.executable, no shell
import sys
import tempfile
import threading
import time
import weakref
from contextlib import suppress
from typing import Any, Callable, Mapping, Sequence

SHM_POSTPROC_RELAY_ENV = "TRTLLM_SHM_POSTPROC_RELAY"
SHM_POSTPROC_RELAY_CAPACITY_MB_ENV = "TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB"
KIND_GENERIC_BATCH, KIND_QUIT_WID = 1, 2
_ENV_SWITCH_ON = ("1", "true", "on", "yes")
_ENV_SWITCH_OFF = ("0", "false", "off", "no")
_RING_FRAME_OVERHEAD_BYTES = 56
_MAX_LANE_PENDING_BYTES = 32 * 1024 * 1024
_DEFAULT_STALL_TIMEOUT_S = 10.0
_DEFAULT_PUSH_TIMEOUT_MS = 5000
_GRACEFUL_DRAIN_S = 1.0
_MAX_ERR_PUT_RETRIES = 3
_ERROR_QUEUE_SNDHWM = 256
_RECENT_TERMINALS_PER_LANE = 256
_LIVE_LOCK = threading.RLock()
_LIVE_RES: set[_RelayResources] = set()
_AT_FORK_REGISTERED = False


def _parse_relay_env_switch(raw: str) -> bool:
    word = raw.strip().lower()
    if not word:
        return False
    if word in _ENV_SWITCH_ON:
        return True
    if word in _ENV_SWITCH_OFF:
        return False
    raise ValueError(
        f"{SHM_POSTPROC_RELAY_ENV}={raw!r}: expected one of "
        f"{', '.join(_ENV_SWITCH_ON)} or {', '.join(_ENV_SWITCH_OFF)}"
    )


def is_shm_postproc_relay_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return whether ``TRTLLM_SHM_POSTPROC_RELAY`` enables the SHM relay.

    Args:
        env: Optional override mapping checked before ``os.environ``.

    Raises:
        ValueError: If the variable is set to an unrecognized non-empty value.
    """
    if env is not None and SHM_POSTPROC_RELAY_ENV in env:
        return _parse_relay_env_switch(str(env[SHM_POSTPROC_RELAY_ENV]))
    from tensorrt_llm._utils import env_switch

    return env_switch(SHM_POSTPROC_RELAY_ENV) is True


def get_shm_postproc_relay_capacity_mb(env: Mapping[str, str] | None = None) -> int:
    """Parse and validate ``TRTLLM_SHM_POSTPROC_RELAY_CAPACITY_MB`` (1..2048 MiB).

    Args:
        env: Optional override mapping checked before ``os.environ``.

    Raises:
        ValueError: If the value is not an integer in ``[1, 2048]``.
    """
    if env is not None and SHM_POSTPROC_RELAY_CAPACITY_MB_ENV in env:
        raw = str(env[SHM_POSTPROC_RELAY_CAPACITY_MB_ENV]).strip() or "64"
    else:
        raw = os.environ.get(SHM_POSTPROC_RELAY_CAPACITY_MB_ENV, "64").strip() or "64"
    try:
        cap = int(raw)
    except ValueError as err:
        raise ValueError(
            f"{SHM_POSTPROC_RELAY_CAPACITY_MB_ENV}={raw!r}: must be an integer in [1, 2048]"
        ) from err
    if not (1 <= cap <= 2048):
        raise ValueError(f"{SHM_POSTPROC_RELAY_CAPACITY_MB_ENV}={cap}: must be in [1, 2048]")
    return cap


def validate_shm_postproc_relay_env(
    env: Mapping[str, str] | None = None,
) -> tuple[bool, int]:
    """Validate SHM relay environment variables and return ``(enabled, cap_mb)``."""
    enabled = is_shm_postproc_relay_enabled(env)
    cap_mb = get_shm_postproc_relay_capacity_mb(env) if enabled else 64
    return enabled, cap_mb


def load_shm_ring() -> Any:
    """Import and return the compiled ``bindings.internal.shm_ring`` module, or ``None``."""
    try:
        import tensorrt_llm.bindings.internal.shm_ring as mod
    except ImportError:
        return None
    return mod


def _load_shm_ring_cls() -> Any:
    mod = load_shm_ring()
    if mod is None:
        raise RuntimeError("tensorrt_llm.bindings.internal.shm_ring is unavailable")
    return mod.ShmRing


def _disarm_after_fork() -> None:
    try:
        for r in _LIVE_RES:
            r.closed, r.proc = True, None
            if r.alive_wfd is not None:
                with suppress(OSError):
                    os.close(r.alive_wfd)
                r.alive_wfd = None
            r.ipc_dir = None
            with suppress(OSError, RuntimeError):
                r.writer.close(unlink_shm=False)
        _LIVE_RES.clear()
    finally:
        _LIVE_LOCK.release()


def _ensure_at_fork_registered() -> None:
    global _AT_FORK_REGISTERED
    if _AT_FORK_REGISTERED or not hasattr(os, "register_at_fork"):
        return
    os.register_at_fork(
        before=_LIVE_LOCK.acquire,
        after_in_parent=_LIVE_LOCK.release,
        after_in_child=_disarm_after_fork,
    )
    _AT_FORK_REGISTERED = True


class RelayFatalError(RuntimeError):
    """Fatal relay error carrying any batch items that were not pushed to SHM."""

    def __init__(
        self,
        msg: str,
        *,
        undelivered_inputs: Sequence[Any] = (),
    ) -> None:
        super().__init__(msg)
        self.undelivered_inputs = tuple(undelivered_inputs)


class RelayLaneFaultError(RelayFatalError):
    """Raised when a postprocess worker lane is faulted and isolated."""

    def __init__(
        self,
        wid: int,
        failed_requests: Sequence[tuple[int, int]] = (),
        *,
        undelivered_inputs: Sequence[Any] = (),
    ) -> None:
        super().__init__(
            f"SHM postprocess relay lane {wid} faulted",
            undelivered_inputs=undelivered_inputs,
        )
        self.wid = wid
        self.failed_requests = tuple(failed_requests)


class RelayOversizeFrameError(RelayFatalError):
    """Raised when one or more serialized singleton items exceed ring capacity."""

    def __init__(
        self,
        wid: int,
        failed_requests: Sequence[tuple[int, int]] = (),
        lane_routed_requests: Sequence[tuple[int, int]] = (),
        *,
        undelivered_inputs: Sequence[Any] = (),
        frame_bytes: int = 0,
    ) -> None:
        size_part = f" ({frame_bytes} bytes)" if frame_bytes > 0 else ""
        super().__init__(
            f"SHM postprocess relay frame{size_part} on lane {wid} exceeds ring capacity; "
            f"increase {SHM_POSTPROC_RELAY_CAPACITY_MB_ENV}",
            undelivered_inputs=undelivered_inputs,
        )
        self.wid = wid
        self.failed_requests = tuple(failed_requests)
        self.lane_routed_requests = tuple(lane_routed_requests)
        self.frame_bytes = frame_bytes


@dataclasses.dataclass(eq=False)
class _RelayResources:
    writer: Any
    proc: subprocess.Popen[bytes] | None
    alive_wfd: int | None
    ipc_dir: str | None = None
    err_queues: dict[int, Any] = dataclasses.field(default_factory=dict)
    closed: bool = False


def _finalize_relay(
    res: _RelayResources,
    timeout_s: float = 2.0,
    *,
    close_error_queues: bool = True,
) -> None:
    with _LIVE_LOCK:
        _LIVE_RES.discard(res)
        res.closed = True
    with suppress(OSError, RuntimeError):
        res.writer.close(unlink_shm=True)
    proc, res.proc = res.proc, None
    try:
        if proc is not None:
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        proc.kill()
                    with suppress(OSError, subprocess.SubprocessError):
                        proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                pass
    finally:
        if res.alive_wfd is not None:
            with suppress(OSError):
                os.close(res.alive_wfd)
            res.alive_wfd = None
    if res.ipc_dir is not None:
        shutil.rmtree(res.ipc_dir, ignore_errors=True)
        res.ipc_dir = None
    if close_error_queues and res.err_queues:
        import zmq

        for q in res.err_queues.values():
            with suppress(OSError, RuntimeError, zmq.ZMQError):
                q.close()
        res.err_queues.clear()


def _has_exported_handles(rsp: Any) -> bool:
    res = getattr(rsp, "result", None)
    if res is None:
        return False
    src = getattr(res, "_py_result", None)
    if src is None:
        src = res
    return bool(
        getattr(src, "mm_embedding_handles", None)
        or getattr(src, "mrope_position_ids_handle", None) is not None
        or getattr(src, "mrope_position_deltas_handle", None) is not None
    )


def _extract_exporting_responses(batch: Sequence[Any]) -> tuple[Any, ...]:
    out = [rsp for item in batch if _has_exported_handles(rsp := getattr(item, "rsp", item))]
    return tuple(out)


def _extract_batch_pairs(
    batch: Sequence[Any],
    *,
    terminal_only: bool = False,
    error_cls: type[Any] | None = None,
) -> list[tuple[int, int]]:
    """Extract ``(client_id, request_id)`` pairs from a postprocess batch."""
    out: list[tuple[int, int]] = []
    for item in batch:
        rsp = getattr(item, "rsp", item)
        cid = getattr(rsp, "client_id", None)
        if type(cid) is not int:
            continue
        if terminal_only:
            if error_cls is not None and type(rsp) is error_cls:
                is_term = True
            else:
                res = getattr(rsp, "result", None)
                if res is not None:
                    is_term = bool(getattr(res, "is_final", False))
                else:
                    is_term = getattr(rsp, "error_msg", None) is not None
            if not is_term:
                continue
        rid = getattr(rsp, "request_id", -1)
        out.append((cid, rid if type(rid) is int else -1))
    return out


class ShmProxyQueue:
    """Queue facade matching ``FusedIpcQueue`` for a single postprocess lane."""

    def __init__(self, relay: ShmPostprocRelay, wid: int, addr: tuple[str, bytes | None]) -> None:
        self._relay, self._wid, self._addr = relay, wid, addr

    @property
    def relay(self) -> ShmPostprocRelay:
        """Return the owning ``ShmPostprocRelay`` instance."""
        return self._relay

    @property
    def address(self) -> tuple[str, bytes | None]:
        """Return the ``(ipc_addr, hmac_key)`` tuple for the worker lane."""
        return self._addr

    def put(self, obj: Any) -> None:
        """Send a batch (or ``None`` quit sentinel) to this postprocess lane."""
        if obj is None:
            self._relay.send_quit(self._wid)
        else:
            self._relay.send_generic(self._wid, obj if isinstance(obj, list) else [obj])

    def close(self) -> None:
        """No-op; the shared relay owns lifecycle teardown."""


class ShmPostprocRelay:
    """Rank-0 POSIX SHM ring writer and relay child process manager.

    Args:
        num_workers: Number of local postprocess worker lanes (``1..64``).
        capacity_mb: Ring data capacity in MiB (``1..2048``).
        socket_sndhwm: ZMQ ``SNDHWM`` for each lane's ``PAIR`` socket.
        lane_stall_timeout_s: Seconds without send progress on a connected lane
            before the lane is faulted (``<= 0`` disables the stall timer).
        push_timeout_ms: Maximum milliseconds to wait for SHM ring space.
        startup_timeout_s: Maximum seconds to wait for relay child readiness.
        proxy_result_addrs: Optional frontend result addresses for direct
            ``ErrorResponse`` delivery on lane fault or relay failure.
        max_lane_pending_bytes: Optional per-lane pending-bytes cap in the
            relay child (defaults to ``32 MiB + ring capacity``).
    """

    def __init__(
        self,
        num_workers: int,
        capacity_mb: int = 64,
        *,
        socket_sndhwm: int = 16,
        lane_stall_timeout_s: float = _DEFAULT_STALL_TIMEOUT_S,
        push_timeout_ms: int = _DEFAULT_PUSH_TIMEOUT_MS,
        startup_timeout_s: float = 30.0,
        proxy_result_addrs: Sequence[tuple[str, bytes | None]] | None = None,
        max_lane_pending_bytes: int | None = None,
    ) -> None:
        if sys.platform != "linux":
            raise RuntimeError("ShmPostprocRelay is only supported on Linux")
        if not (1 <= num_workers <= 64):
            raise ValueError(f"num_workers must be in [1, 64], got {num_workers}")
        self._num_workers = num_workers
        self._cap_bytes = capacity_mb * 1024 * 1024
        self._push_timeout_ms = push_timeout_ms
        self._proxy_addrs = list(proxy_result_addrs) if proxy_result_addrs else None
        self._faulted: set[int] = set()
        self._logged_faulted: set[int] = set()
        self._reported_cids: set[int] = set()
        self._exhausted_cids: set[int] = set()
        self._pending_err_buckets: dict[int, tuple[list[Any], int]] = {}
        self._lane_seqs = [0] * num_workers
        self._in_flight: list[collections.deque[tuple[int, list[tuple[int, int]]]]] = [
            collections.deque() for _ in range(num_workers)
        ]
        self._in_flight_exports: list[collections.deque[tuple[int, tuple[Any, ...]]]] = [
            collections.deque() for _ in range(num_workers)
        ]
        self._recent_terminals: list[collections.deque[tuple[int, int]]] = [
            collections.deque(maxlen=_RECENT_TERMINALS_PER_LANE) for _ in range(num_workers)
        ]
        self._release_response: Callable[[Any], None] | None = None
        self._error_cls: type[Any] | None = None
        with suppress(ImportError):
            from .utils import ErrorResponse

            self._error_cls = ErrorResponse
        ring_cls = _load_shm_ring_cls()
        self._shm_name = f"/trtllm_r0pp_{os.getpid()}_{os.urandom(6).hex()}"
        writer = ring_cls(self._shm_name, self._cap_bytes)
        self._res = _RelayResources(writer, None, None)
        with _LIVE_LOCK:
            _ensure_at_fork_registered()
            _LIVE_RES.add(self._res)
        self._finalizer = weakref.finalize(self, _finalize_relay, self._res)
        rfd: int | None = None
        wfd: int | None = None
        alive_rfd: int | None = None
        try:
            base_tmp = "/tmp" if len(tempfile.gettempdir()) > 60 else None  # nosec B108
            self._res.ipc_dir = tempfile.mkdtemp(prefix="trtllm_r0pp_", dir=base_tmp)
            rfd, wfd = os.pipe()
            alive_rfd, alive_wfd = os.pipe()
            self._res.alive_wfd = alive_wfd
            pending_cap = (
                max_lane_pending_bytes
                if max_lane_pending_bytes is not None
                else (_MAX_LANE_PENDING_BYTES + self._cap_bytes)
            )
            cfg = json.dumps(
                [
                    self._shm_name,
                    num_workers,
                    wfd,
                    alive_rfd,
                    socket_sndhwm,
                    lane_stall_timeout_s,
                    self._res.ipc_dir,
                    pending_cap,
                ]
            )
            child_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(
                    (
                        "SLURM_",
                        "PMIX_",
                        "PMI_",
                        "OMPI_",
                        "MPI_",
                        "UCX_",
                        "I_MPI_",
                        "HYDRA_",
                        "MPICH_",
                        "MV2_",
                        "CRAY_",
                    )
                )
            }
            child_env.update(
                TLLM_DISABLE_MPI="1",
                TRT_LLM_NO_LIB_INIT="1",
                CUDA_VISIBLE_DEVICES="",
            )
            bootstrap = (
                "import sys; sys.path.pop(0) if sys.path and sys.path[0] == '' else None; "
                "import runpy; p = sys.argv[1]; sys.argv = sys.argv[1:]; "
                "runpy.run_path(p, run_name='__main__')"
            )
            # Isolate the relay child in its own session so process-group signals aimed at
            # rank 0 during startup do not stop the child before it attaches and unlinks /dev/shm.
            proc = subprocess.Popen(  # nosec B603 - fixed argv using sys.executable, no shell
                [sys.executable, "-u", "-c", bootstrap, os.path.abspath(__file__), cfg],
                env=child_env,
                pass_fds=(wfd, alive_rfd),
                close_fds=True,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._res.proc = proc
            os.close(wfd)
            wfd = None
            os.close(alive_rfd)
            alive_rfd = None
            buf, dl = b"", time.monotonic() + startup_timeout_s
            with selectors.DefaultSelector() as sel:
                sel.register(rfd, selectors.EVENT_READ)
                while b"\n" not in buf:
                    rem = dl - time.monotonic()
                    if rem <= 0 or not sel.select(timeout=rem):
                        raise TimeoutError(f"relay child timed out after {startup_timeout_s}s")
                    data = os.read(rfd, 4096)
                    if not data:
                        break
                    buf += data
            os.close(rfd)
            rfd = None
            line = buf.split(b"\n", 1)[0].decode("utf-8", "replace")
            if not line:
                raise RuntimeError(f"relay child exited early (rc={proc.poll()})")
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(f"relay child init error: {msg['error']}")
            writer.unlink_shm()
            self._addrs: list[tuple[str, bytes | None]] = [
                (addr, bytes.fromhex(key) if key else None) for addr, key in msg["addrs"]
            ]
            self._queues = [ShmProxyQueue(self, i, self._addrs[i]) for i in range(num_workers)]
        except BaseException:
            for fd in (rfd, wfd, alive_rfd):
                if fd is not None:
                    with suppress(OSError):
                        os.close(fd)
            self.close()
            raise

    @property
    def shm_name(self) -> str:
        """Return the POSIX ``/dev/shm`` ring name."""
        return self._shm_name

    @property
    def addresses(self) -> list[tuple[str, bytes | None]]:
        """Return the per-lane ``(ipc_addr, hmac_key)`` addresses."""
        return list(self._addrs)

    @property
    def child_pid(self) -> int | None:
        """Return the relay child PID if alive, else ``None``."""
        return self._res.proc.pid if self._res.proc is not None else None

    @property
    def ipc_dir(self) -> str | None:
        """Return the parent-owned IPC socket directory, or ``None`` after close."""
        return self._res.ipc_dir

    @property
    def proxy_queues(self) -> list[ShmProxyQueue]:
        """Return the per-lane ``ShmProxyQueue`` facades."""
        return self._queues

    @property
    def faulted_lanes(self) -> frozenset[int]:
        """Return the set of currently faulted lane indices."""
        mask = 0 if self._res.closed else int(self._res.writer.faulted_mask())
        return frozenset(self._faulted | {w for w in range(self._num_workers) if (mask >> w) & 1})

    def is_child_dead(self) -> int | None:
        """Return the relay child exit code if it has exited, else ``None``."""
        p = self._res.proc
        return p.poll() if (p is not None and not self._res.closed) else None

    def _is_bad(self, wid: int) -> bool:
        return wid in self._faulted or (
            not self._res.closed and bool((int(self._res.writer.faulted_mask()) >> wid) & 1)
        )

    def _check_alive(self, undelivered_inputs: Sequence[Any] = ()) -> None:
        if (rc := self.is_child_dead()) is not None:
            raise RelayFatalError(
                f"shm_postproc_relay child exited unexpectedly (rc={rc})",
                undelivered_inputs=undelivered_inputs,
            )

    def pick_lane(self, client_id: int) -> int:
        """Pick a healthy postprocess lane for a new request, preferring ``client_id % n``."""
        n = self._num_workers
        primary = client_id % n
        mask = 0 if self._res.closed else int(self._res.writer.faulted_mask())
        if not ((mask >> primary) & 1) and primary not in self._faulted:
            return primary
        healthy = [w for w in range(n) if not ((mask >> w) & 1) and w not in self._faulted]
        if not healthy:
            return primary
        return healthy[(client_id // n) % len(healthy)]

    def mark_lane_faulted(self, wid: int) -> None:
        """Mark lane ``wid`` as faulted in shared memory and locally."""
        if not self._res.closed:
            self._res.writer.mark_lane_faulted(wid)

    def _trim_acked(self, wid: int) -> None:
        ack, q = int(self._res.writer.lane_ack_seq(wid)), self._in_flight[wid]
        while q and q[0][0] <= ack:
            q.popleft()
        eqs = getattr(self, "_in_flight_exports", None)
        if eqs is not None:
            eq = eqs[wid]
            while eq and eq[0][0] <= ack:
                eq.popleft()

    def _drain_lane_undelivered(self, wid: int) -> list[tuple[int, int]]:
        self._faulted.add(wid)
        # Read the native fault mask before lane_ack_seq: the child acks every sent
        # frame before setting a lane's fault bit, so only lanes in the native mask
        # on an open ring have a known-unconsumed unacked tail safe to release.
        mask = 0 if self._res.closed else int(self._res.writer.faulted_mask())
        if not self._res.closed:
            self._trim_acked(wid)
        release = bool((mask >> wid) & 1)
        out: list[tuple[int, int]] = []
        while self._in_flight[wid]:
            out.extend(self._in_flight[wid].popleft()[1])
        while self._recent_terminals[wid]:
            out.append(self._recent_terminals[wid].popleft())
        eqs = getattr(self, "_in_flight_exports", None)
        if eqs is not None and eqs[wid]:
            release_fn = None
            if release:
                release_fn = getattr(self, "_release_response", None)
                if release_fn is None:
                    with suppress(ImportError):
                        from .._torch.pyexecutor.llm_request import (
                            release_undelivered_response as release_fn,
                        )
            while eqs[wid]:
                _, rsps = eqs[wid].popleft()
                if release_fn is not None:
                    for rsp in rsps:
                        release_fn(rsp)
        return out

    def drain_all_undelivered(self) -> list[tuple[int, int]]:
        """Drain all tracked in-flight and recent terminal pairs across every lane."""
        out: list[tuple[int, int]] = []
        for w in range(self._num_workers):
            out.extend(self._drain_lane_undelivered(w))
        return out

    def poll_new_faults(self) -> list[tuple[int, list[tuple[int, int]]]]:
        """Return newly faulted lanes and their undelivered ``(client_id, request_id)`` pairs."""
        if self._res.closed:
            return []
        mask = int(self._res.writer.faulted_mask())
        out: list[tuple[int, list[tuple[int, int]]]] = []
        for w in range(self._num_workers):
            if ((mask >> w) & 1) and w not in self._faulted:
                out.append((w, self._drain_lane_undelivered(w)))
        return out

    def _route_oversize_singleton(self, wid: int, item: Any, wire_len: int) -> None:
        pairs = _extract_batch_pairs([item])
        if pairs and hasattr(item, "rsp"):
            cid, rid = pairs[0]
            err_cls = self._error_cls
            if err_cls is None:
                from .utils import ErrorResponse as err_cls
            if not isinstance(item.rsp, err_cls):
                err_msg = (
                    f"Postprocess response ({wire_len} bytes) on lane {wid} exceeds SHM relay "
                    f"ring capacity ({self._cap_bytes} bytes; increase {SHM_POSTPROC_RELAY_CAPACITY_MB_ENV})"
                )
                try:
                    err_inp = type(item)(rsp=err_cls(cid, err_msg, rid))
                except TypeError:
                    err_inp = None
                if err_inp is not None:
                    try:
                        self.send_generic(wid, [err_inp])
                    except RelayOversizeFrameError:
                        pass
                    except RelayLaneFaultError as exc:
                        raise RelayLaneFaultError(
                            exc.wid,
                            exc.failed_requests,
                            undelivered_inputs=(item,),
                        ) from None
                    except RelayFatalError as exc:
                        raise RelayFatalError(str(exc), undelivered_inputs=(item,)) from None
                    else:
                        raise RelayOversizeFrameError(
                            wid, (), pairs, undelivered_inputs=(item,), frame_bytes=wire_len
                        )
        raise RelayOversizeFrameError(
            wid, pairs, (), undelivered_inputs=(item,), frame_bytes=wire_len
        )

    def _send_split(self, wid: int, batch: list[Any]) -> None:
        mid = len(batch) // 2
        halves = (batch[:mid], batch[mid:])
        failed: list[tuple[int, int]] = []
        routed: list[tuple[int, int]] = []
        undelivered: list[Any] = []
        max_frame_bytes = 0
        had_oversize = False
        for idx, raw_sub in enumerate(halves):
            dropped = {cid for cid, _ in (*failed, *routed)}
            if dropped:
                sub: list[Any] = []
                for item in raw_sub:
                    cid = getattr(getattr(item, "rsp", item), "client_id", None)
                    if cid in dropped:
                        undelivered.append(item)
                    else:
                        sub.append(item)
            else:
                sub = raw_sub
            if not sub:
                continue
            try:
                self.send_generic(wid, sub)
            except RelayOversizeFrameError as exc:
                had_oversize = True
                failed.extend(exc.failed_requests)
                routed.extend(exc.lane_routed_requests)
                undelivered.extend(exc.undelivered_inputs)
                max_frame_bytes = max(max_frame_bytes, exc.frame_bytes)
            except RelayFatalError as exc:
                extra = [*undelivered, *exc.undelivered_inputs]
                for rem in halves[idx + 1 :]:
                    extra.extend(rem)
                if isinstance(exc, RelayLaneFaultError):
                    raise RelayLaneFaultError(
                        exc.wid, exc.failed_requests, undelivered_inputs=extra
                    ) from None
                raise RelayFatalError(str(exc), undelivered_inputs=extra) from None
        if had_oversize:
            raise RelayOversizeFrameError(
                wid,
                failed,
                routed,
                undelivered_inputs=undelivered,
                frame_bytes=max_frame_bytes,
            )

    def send_generic(self, wid: int, batch: list[Any]) -> None:
        """Pickle and push a postprocess batch for lane ``wid`` into the SHM ring."""
        if self._res.closed:
            raise RelayFatalError("ShmPostprocRelay is closed", undelivered_inputs=batch)
        if self._is_bad(wid):
            raise RelayLaneFaultError(
                wid, self._drain_lane_undelivered(wid), undelivered_inputs=batch
            )
        wire = pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
        if len(batch) > 1 and len(wire) + _RING_FRAME_OVERHEAD_BYTES >= self._cap_bytes:
            self._send_split(wid, batch)
            return
        self._trim_acked(wid)
        seq = self._lane_seqs[wid] + 1
        try:
            ok = self._res.writer.push_frame(
                wid, KIND_GENERIC_BATCH, wire, seq, self._push_timeout_ms
            )
        except ValueError:
            if len(batch) > 1:
                self._send_split(wid, batch)
                return
            self._route_oversize_singleton(wid, batch[0], len(wire))
            return
        if not ok:
            self._check_alive(undelivered_inputs=batch)
            if self._is_bad(wid):
                raise RelayLaneFaultError(
                    wid, self._drain_lane_undelivered(wid), undelivered_inputs=batch
                )
            raise RelayFatalError(
                f"ShmPostprocRelay push failed/timed out (wid={wid}, bytes={len(wire)})",
                undelivered_inputs=batch,
            )
        self._lane_seqs[wid] = seq
        term_pairs = _extract_batch_pairs(batch, terminal_only=True, error_cls=self._error_cls)
        if term_pairs:
            self._in_flight[wid].append((seq, term_pairs))
            self._recent_terminals[wid].extend(term_pairs)
        export_rsps = _extract_exporting_responses(batch)
        if export_rsps and (eqs := getattr(self, "_in_flight_exports", None)) is not None:
            eqs[wid].append((seq, export_rsps))

    def send_quit(self, wid: int, *, timeout_ms: int | None = None) -> None:
        """Push a quit sentinel for lane ``wid``, raising on lane fault or relay error."""
        if self._res.closed:
            raise RelayFatalError("ShmPostprocRelay is closed")
        if self._is_bad(wid):
            raise RelayLaneFaultError(wid, self._drain_lane_undelivered(wid))
        push_timeout_ms = self._push_timeout_ms if timeout_ms is None else max(0, int(timeout_ms))
        if not self._res.writer.push_frame(wid, KIND_QUIT_WID, b"", 0, push_timeout_ms):
            self._check_alive()
            if self._is_bad(wid):
                raise RelayLaneFaultError(wid, self._drain_lane_undelivered(wid))
            raise RelayFatalError(f"ShmPostprocRelay quit push timed out (wid={wid})")

    def dispatch_batches(
        self,
        worker: Any,
        postproc_batches: Sequence[list[Any]],
        rsp_batch: list[Any],
        *,
        release_response: Callable[[Any], None] | None = None,
    ) -> None:
        """Dispatch per-lane postprocess batches and handle oversize, lane fault, and relay death."""
        if release_response is not None:
            self._release_response = release_response
        relay_dead = False
        for wid, batch in enumerate(postproc_batches):
            if not batch:
                continue
            try:
                self._queues[wid].put(batch)
            except RelayOversizeFrameError as exc:
                if release_response is not None:
                    for item in exc.undelivered_inputs:
                        release_response(getattr(item, "rsp", item))
                handle_relay_oversize(
                    worker,
                    self,
                    wid,
                    exc.failed_requests,
                    rsp_batch,
                    exc.lane_routed_requests,
                )
            except RelayLaneFaultError as exc:
                undelivered = exc.undelivered_inputs or tuple(batch)
                if release_response is not None:
                    for item in undelivered:
                        release_response(getattr(item, "rsp", item))
                batch_pairs = _extract_batch_pairs(undelivered)
                handle_relay_lane_fault(
                    worker,
                    self,
                    wid,
                    (*batch_pairs, *exc.failed_requests),
                    rsp_batch,
                )
            except RuntimeError as exc:
                relay_dead = True
                undelivered = (
                    exc.undelivered_inputs
                    if isinstance(exc, RelayFatalError) and exc.undelivered_inputs
                    else tuple(batch)
                )
                remaining_batches: list[Sequence[Any]] = [
                    undelivered,
                    *postproc_batches[wid + 1 :],
                ]
                if release_response is not None:
                    for rem_batch in remaining_batches:
                        for item in rem_batch:
                            release_response(getattr(item, "rsp", item))
                handle_relay_dead(worker, self, remaining_batches, exc, rsp_batch)
                break
        if not relay_dead:
            retry_pending_relay_errors(worker, self)
            if (rc := self.is_child_dead()) is not None:
                handle_relay_dead(
                    worker,
                    self,
                    (),
                    RelayFatalError(f"shm_postproc_relay child exited unexpectedly (rc={rc})"),
                    rsp_batch,
                )
            else:
                for wid, failed_reqs in self.poll_new_faults():
                    handle_relay_lane_fault(worker, self, wid, failed_reqs, rsp_batch)

    def get_error_queue(self, fid: int) -> Any:
        """Lazily open a direct PUSH queue to frontend ``fid`` for error delivery."""
        if self._res.closed or not self._proxy_addrs:
            return None
        fid = fid if 0 <= fid < len(self._proxy_addrs) else 0
        if (q := self._res.err_queues.get(fid)) is None:
            import zmq

            from .ipc import FusedIpcQueue

            q = FusedIpcQueue(
                self._proxy_addrs[fid],
                is_server=False,
                fuse_message=False,
                socket_type=zmq.PUSH,
                name=f"shm_relay_err_{fid}",
                socket_options={zmq.SNDHWM: _ERROR_QUEUE_SNDHWM, zmq.LINGER: 0},
            )
            self._res.err_queues[fid] = q
        return q

    def close(self, timeout_s: float = 2.0, *, close_error_queues: bool = True) -> None:
        """Close the SHM ring, reap the relay child, remove the IPC dir, and close error queues."""
        self._finalizer.detach()
        _finalize_relay(self._res, timeout_s, close_error_queues=close_error_queues)


def _set_worker_fatal_error(worker: Any, err: Exception) -> None:
    clean_err = RuntimeError(str(err)) if type(err) is not RuntimeError else err
    setter = getattr(worker, "_set_fatal_error", None)
    if setter is not None:
        setter(clean_err)
    elif hasattr(worker, "_error_queue"):
        worker._error_queue.put(clean_err)


def _retire_reported(worker: Any, cids: Sequence[int]) -> None:
    retire = getattr(worker, "_retire_and_abort_client", None)
    if retire is not None:
        for cid in cids:
            retire(cid)
        return
    lock = getattr(worker, "_results_lock", None)
    for cid in cids:
        if lock is not None:
            with lock:
                if cid not in worker._results:
                    continue
                if hasattr(worker, "_refused_client_ids"):
                    worker._refused_client_ids.add(cid)
                with suppress(RuntimeError, ValueError, OSError):
                    worker.abort_request(cid)
                worker._pop_result(cid)
        elif cid in worker._results:
            with suppress(RuntimeError, ValueError, OSError):
                worker.abort_request(cid)
            worker._pop_result(cid)


def _put_error_nonblocking(q: Any, sub: list[Any]) -> None:
    inner = getattr(q, "queue", None)
    if inner is not None and hasattr(inner, "put_nowait"):
        inner.put_nowait(sub)
    else:
        q.put(sub)


def _deliver_errors(
    worker: Any,
    relay: ShmPostprocRelay | None,
    affected: dict[int, int],
    msg: str,
    rsp_batch: list[Any],
) -> None:
    import zmq

    from tensorrt_llm.logger import logger

    from .utils import ErrorResponse, bucket_responses_by_frontend

    pending_cids = (
        {e.client_id for items, _ in relay._pending_err_buckets.values() for e in items}
        if relay is not None
        else set()
    )
    exhausted_cids = getattr(relay, "_exhausted_cids", ()) if relay is not None else ()
    errs = [
        ErrorResponse(cid, msg, rid)
        for cid, rid in affected.items()
        if relay is None
        or (
            cid not in relay._reported_cids
            and cid not in pending_cids
            and cid not in exhausted_cids
        )
    ]
    if not errs:
        return
    if worker.frontend_result_queues is not None or worker.result_queue is not None:
        rsp_batch.extend(errs)
        if relay is not None:
            relay._reported_cids.update(e.client_id for e in errs)
        _retire_reported(worker, [e.client_id for e in errs])
        return
    if relay is None or not relay._proxy_addrs:
        _set_worker_fatal_error(worker, RuntimeError(msg))
        return
    buckets = (
        bucket_responses_by_frontend(errs, len(relay._proxy_addrs))
        if len(relay._proxy_addrs) > 1
        else [errs]
    )
    for fid, sub in enumerate(buckets):
        if not sub:
            continue
        q = relay.get_error_queue(fid)
        if q is None:
            _set_worker_fatal_error(worker, RuntimeError(msg))
            continue
        try:
            _put_error_nonblocking(q, sub)
        except (OSError, RuntimeError, zmq.ZMQError) as err:
            logger.warning(f"Failed delivering ErrorResponse to frontend {fid}: {err}")
            prev, attempts = relay._pending_err_buckets.get(fid, ([], 0))
            relay._pending_err_buckets[fid] = (prev + sub, attempts)
        else:
            relay._reported_cids.update(e.client_id for e in sub)
            _retire_reported(worker, [e.client_id for e in sub])


def retry_pending_relay_errors(worker: Any, relay: ShmPostprocRelay | None) -> None:
    """Retry any pending frontend ``ErrorResponse`` buckets up to the bounded limit."""
    if relay is None or not relay._pending_err_buckets:
        return
    import zmq

    from tensorrt_llm.logger import logger

    for fid, (sub, attempts) in list(relay._pending_err_buckets.items()):
        q = relay.get_error_queue(fid)
        if q is None:
            del relay._pending_err_buckets[fid]
            continue
        try:
            _put_error_nonblocking(q, sub)
        except (OSError, RuntimeError, zmq.ZMQError) as err:
            attempts += 1
            if attempts >= _MAX_ERR_PUT_RETRIES:
                del relay._pending_err_buckets[fid]
                exhausted = getattr(relay, "_exhausted_cids", None)
                if exhausted is None:
                    exhausted = set()
                    relay._exhausted_cids = exhausted
                cids = [e.client_id for e in sub]
                exhausted.update(cids)
                _retire_reported(worker, cids)
                logger.error(
                    f"Dropping {len(sub)} ErrorResponse(s) for frontend {fid} after "
                    f"{attempts} failed retries: {err}"
                )
                _set_worker_fatal_error(
                    worker,
                    RuntimeError(
                        f"Failed delivering ErrorResponse to frontend {fid} after "
                        f"{attempts} retries: {err}"
                    ),
                )
            else:
                relay._pending_err_buckets[fid] = (sub, attempts)
        else:
            del relay._pending_err_buckets[fid]
            relay._reported_cids.update(e.client_id for e in sub)
            _retire_reported(worker, [e.client_id for e in sub])


def _flush_pending_retries_bounded(worker: Any, relay: ShmPostprocRelay | None) -> None:
    for _ in range(_MAX_ERR_PUT_RETRIES):
        if relay is None or not relay._pending_err_buckets:
            break
        retry_pending_relay_errors(worker, relay)


def handle_relay_oversize(
    worker: Any,
    relay: ShmPostprocRelay | None,
    wid: int,
    failed_reqs: Sequence[tuple[int, int]],
    rsp_batch: list[Any],
    lane_routed_reqs: Sequence[tuple[int, int]] = (),
) -> None:
    """Emit ``ErrorResponse`` and retire requests whose serialized frame exceeded ring capacity."""
    from tensorrt_llm.logger import logger

    cap_mb = (relay._cap_bytes // (1024 * 1024)) if relay is not None else 0
    msg = (
        f"Postprocess response on lane {wid} exceeds SHM relay ring capacity "
        f"({cap_mb} MiB; increase {SHM_POSTPROC_RELAY_CAPACITY_MB_ENV})"
    )
    if failed_reqs or lane_routed_reqs:
        logger.error(f"{msg} (direct={len(failed_reqs)}, lane_routed={len(lane_routed_reqs)})")
    if lane_routed_reqs:
        _retire_reported(worker, [cid for cid, _ in lane_routed_reqs])
    if failed_reqs:
        _deliver_errors(worker, relay, dict(failed_reqs), msg, rsp_batch)


def handle_relay_lane_fault(
    worker: Any,
    relay: ShmPostprocRelay | None,
    wid: int,
    failed_reqs: Sequence[tuple[int, int]],
    rsp_batch: list[Any],
) -> None:
    """Isolate a faulted postprocess lane, fail its active requests, and escalate if all lanes fail."""
    from tensorrt_llm.logger import logger

    n = worker.postproc_config.num_postprocess_workers
    all_faulted = relay is not None and len(relay.faulted_lanes) >= relay._num_workers
    if relay is None or wid not in relay._logged_faulted:
        logger.error(
            f"SHM postprocess lane {wid} faulted "
            f"({len(relay.faulted_lanes) if relay is not None else 1}/{n} lanes faulted); "
            "isolating lane and failing its requests."
        )
        if relay is not None:
            relay._logged_faulted.add(wid)

    affected: dict[int, int] = dict(failed_reqs)
    lock = getattr(worker, "_results_lock", None)
    if lock is not None:
        with lock:
            items = list(worker._results.items())
            cid_to_rid = dict(worker._client_id_to_request_id)
    else:
        items = list(worker._results.items())
        cid_to_rid = dict(worker._client_id_to_request_id)

    for cid, res_obj in items:
        if all_faulted:
            affected.setdefault(cid, cid_to_rid.get(cid, -1))
            continue
        if res_obj is not None and not getattr(res_obj, "_params_transmitted", True):
            continue
        lane = getattr(res_obj, "_postproc_lane", None)
        if (lane if lane is not None else (cid % n)) == wid:
            affected.setdefault(cid, cid_to_rid.get(cid, -1))

    _deliver_errors(
        worker, relay, affected, f"Postprocess worker lane {wid} faulted or stalled", rsp_batch
    )
    if all_faulted:
        _flush_pending_retries_bounded(worker, relay)
        _set_worker_fatal_error(
            worker, RuntimeError("All SHM postprocess worker lanes have faulted")
        )


def handle_relay_dead(
    worker: Any,
    relay: ShmPostprocRelay | None,
    unsent_batches: Sequence[Sequence[Any]],
    err: Exception,
    rsp_batch: list[Any],
) -> None:
    """Fail all active/unsent requests after relay death, flush retries, and set sticky fatal error."""
    from tensorrt_llm.logger import logger

    logger.error(f"SHM postproc relay fatal failure: {err}")
    retry_pending_relay_errors(worker, relay)
    affected: dict[int, int] = {}
    for batch in unsent_batches:
        for cid, rid in _extract_batch_pairs(batch):
            affected.setdefault(cid, rid)
    if relay is not None:
        for cid, rid in relay.drain_all_undelivered():
            affected.setdefault(cid, rid)
    lock = getattr(worker, "_results_lock", None)
    if lock is not None:
        with lock:
            active_cids = list(worker._results.keys())
            cid_to_rid = dict(worker._client_id_to_request_id)
    else:
        active_cids = list(worker._results.keys())
        cid_to_rid = dict(worker._client_id_to_request_id)
    for cid in active_cids:
        affected.setdefault(cid, cid_to_rid.get(cid, -1))
    _deliver_errors(worker, relay, affected, f"SHM postprocess relay failed: {err}", rsp_batch)
    _flush_pending_retries_bounded(worker, relay)
    _set_worker_fatal_error(worker, err)


def _run_child(cfg: list[Any]) -> None:
    (
        shm_name,
        num_workers,
        ready_fd,
        alive_fd,
        sndhwm,
        stall_s,
        ipc_dir,
        max_lane_pending_bytes,
    ) = cfg
    import zmq

    ring_cls = _load_shm_ring_cls()
    ctx = zmq.Context()
    reader: Any = None
    # Each lane: [sock, hmac_key, pending_q, pending_bytes, stall_since, unacked_seqs, ever_sent]
    lanes: list[list[Any]] = []
    poller = zmq.Poller()
    alive_sel = selectors.DefaultSelector()
    alive_sel.register(alive_fd, selectors.EVENT_READ)

    def fault_lane(wid: int) -> None:
        ln = lanes[wid]
        if ln[0] is not None:
            with suppress(KeyError, zmq.ZMQError):
                poller.unregister(ln[0])
            ln[0].close(linger=0)
            ln[0] = None
        ln[2].clear()
        ln[3] = 0
        ln[4] = None
        ln[5].clear()
        reader.mark_lane_faulted(wid)

    def drain_lane(wid: int, now: float) -> None:
        ln = lanes[wid]
        if ln[0] is None or not ln[2]:
            return
        prog = False
        while ln[2]:
            pl, seq = ln[2][0]
            try:
                ln[0].send(pl, flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            except zmq.ZMQError:
                fault_lane(wid)
                return
            ln[2].popleft()
            ln[3] -= len(pl)
            ln[6] = True
            prog = True
            if seq:
                reader.ack_lane(wid, seq)
        if prog:
            now = time.monotonic()
        if not ln[2]:
            ln[4] = None
        elif ln[6]:
            ln[4] = now if (prog or ln[4] is None) else ln[4]
            if stall_s > 0.0 and (now - ln[4]) >= stall_s:
                fault_lane(wid)

    try:
        reader = ring_cls(shm_name, 0)
        reader.unlink_shm()
        addrs: list[list[str | None]] = []
        for i in range(num_workers):
            s = ctx.socket(zmq.PAIR)
            s.setsockopt(zmq.SNDHWM, sndhwm)
            s.setsockopt(zmq.LINGER, 0)
            addr = f"ipc://{ipc_dir}/pp_{i}.ipc"
            s.bind(addr)
            key = os.urandom(32)
            lanes.append([s, key, collections.deque(), 0, None, collections.deque(), False])
            addrs.append([addr, key.hex()])
        os.write(ready_fd, (json.dumps({"addrs": addrs}) + "\n").encode("utf-8"))
        os.close(ready_fd)
        ready_fd = -1
        quit_wire = pickle.dumps(None, protocol=pickle.HIGHEST_PROTOCOL)
        drain_end: float | None = None
        while True:
            connected_pending = [ln[0] for ln in lanes if ln[0] is not None and ln[2] and ln[6]]
            recs = reader.pop_batch(64, 0 if connected_pending else 50) if drain_end is None else []
            now = time.monotonic()
            fmask = int(reader.faulted_mask())
            if fmask:
                for w in range(num_workers):
                    if ((fmask >> w) & 1) and lanes[w][0] is not None:
                        fault_lane(w)
            for wid, kind, seq, data in recs:
                if wid >= num_workers or lanes[wid][0] is None:
                    continue
                wire = quit_wire if kind == KIND_QUIT_WID else data
                pl = wire + hmac.new(lanes[wid][1], wire, hashlib.sha256).digest()
                lanes[wid][2].append((pl, seq))
                lanes[wid][3] += len(pl)
                drain_lane(wid, now)
                if (
                    lanes[wid][0] is not None
                    and len(lanes[wid][2]) > 1
                    and lanes[wid][3] > max_lane_pending_bytes
                ):
                    fault_lane(wid)
            for w in range(num_workers):
                drain_lane(w, now)
            if drain_end is None and not recs:
                if reader.is_closed_and_empty():
                    if not any(ln[0] is not None and ln[2] for ln in lanes):
                        break
                    drain_end = time.monotonic() + _GRACEFUL_DRAIN_S
                elif not reader.is_writer_closed():
                    try:
                        if alive_sel.select(timeout=0) and not os.read(alive_fd, 64):
                            break
                    except OSError:
                        break
            if drain_end is not None:
                if (
                    not any(ln[0] is not None and ln[2] for ln in lanes)
                    or time.monotonic() >= drain_end
                ):
                    break
            connected_pending = [ln[0] for ln in lanes if ln[0] is not None and ln[2] and ln[6]]
            if connected_pending:
                for s in connected_pending:
                    poller.register(s, zmq.POLLOUT)
                poller.poll(20 if drain_end is not None else 1)
                for s in connected_pending:
                    with suppress(KeyError, zmq.ZMQError):
                        poller.unregister(s)
            elif drain_end is not None and any(ln[0] is not None and ln[2] for ln in lanes):
                time.sleep(0.02)
    except Exception as exc:
        if ready_fd >= 0:
            with suppress(OSError):
                os.write(ready_fd, (json.dumps({"error": repr(exc)}) + "\n").encode("utf-8"))
    finally:
        with suppress(OSError, ValueError):
            alive_sel.close()
        for fd in (ready_fd, alive_fd):
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
        for ln in lanes:
            if ln[0] is not None:
                ln[0].close(linger=0)
        if reader is not None:
            with suppress(OSError, RuntimeError):
                reader.close(unlink_shm=False)
        ctx.term()


if __name__ == "__main__":
    _run_child(json.loads(sys.argv[1]))
