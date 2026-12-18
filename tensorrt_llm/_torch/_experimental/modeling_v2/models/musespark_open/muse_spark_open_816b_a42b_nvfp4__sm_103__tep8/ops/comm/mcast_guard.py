# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fabric multicast guard for the shared-EP GEN ranks (``MUSESPARK_OPEN_MCAST_GUARD=1``, default
off: nothing is patched, probed or registered).

A rack whose fabric multicast capacity is exhausted fails GEN init with ``SparseMcast: CUDA_ERROR_OUT_OF_MEMORY`` only
after a full model load. With the knob:

* ``probe()`` (once per process, when the shared-EP domain is built, before its transports): create, add this device to
  and release ``MUSESPARK_OPEN_MCAST_PROBE_N`` (default 48) two-device fabric multicast objects. Out-of-memory /
  insufficient-resources logs ``[musespark_open] rack multicast exhausted: ...`` (host, device, objects made, CUDA
  error) and raises, so the GEN rank exits at once; any other error only warns. Logs the
  probe time.
* counting: every multicast allocation of this rank (``_make_mnnvl_mcast_buffer`` and the shared-EP ``mcast_buffer``:
  one object each; ``SparseMcast``: its bound objects); a rate-limited line ``[musespark_open] multicast objects on this
  rank: N (...)`` when the count changes (at most every 30 s) and at exit.
* release on exit: an ``atexit`` hook and a chained SIGTERM handler close every registered ``SparseMcast`` (local
  unmap / unbind / release) in a daemon thread bounded by ``MUSESPARK_OPEN_MCAST_RELEASE_S`` (default 3) seconds, then
  hand SIGTERM to the previous handler (or the default action). Best effort; never on the hot path.
"""

from __future__ import annotations

import atexit
import os
import signal
import socket
import threading
import time
import weakref

ENABLED = os.environ.get("MUSESPARK_OPEN_MCAST_GUARD", "").strip() == "1"
PROBE_N = int(os.environ.get("MUSESPARK_OPEN_MCAST_PROBE_N", "48") or 48)
RELEASE_S = float(os.environ.get("MUSESPARK_OPEN_MCAST_RELEASE_S", "3") or 3)

_lock = threading.Lock()
_counts = {"mnnvl": 0, "shared_ep": 0, "sparse": 0}
_sparse = weakref.WeakSet()
_state = {"installed": False, "probed": False, "logged": None, "released": False, "prev_term": None}


def _log(msg: str, error: bool = False, warn: bool = False) -> None:
    try:
        from tensorrt_llm.logger import logger

        (logger.error if error else logger.warning if warn else logger.info)(
            f"[musespark_open] {msg}"
        )
    except Exception:  # noqa: BLE001
        print(f"[musespark_open] {msg}", flush=True)


def total() -> int:
    return sum(_counts.values())


def note(kind: str, n: int = 1) -> None:
    """``n`` multicast objects allocated by this rank (``kind``: mnnvl / shared_ep / sparse)."""
    if not ENABLED:
        return
    with _lock:
        _counts[kind] = _counts.get(kind, 0) + int(n)


def note_sparse(mc) -> None:
    """A ``SparseMcast``: count its bound objects and close it at exit."""
    if not ENABLED:
        return
    note("sparse", int(getattr(mc, "objects", 0) or 0))
    _sparse.add(mc)


def probe() -> None:
    """Once per process: PROBE_N fabric multicast objects (two-device teams) created, this device added, then released.
    Out-of-memory / insufficient-resources -> log the exhausted line and raise; any other error -> warn and go on."""
    if not ENABLED or _state["probed"]:
        return
    _state["probed"] = True
    import torch
    from cuda.bindings import driver as cu

    dev = torch.cuda.current_device()
    t0 = time.time()
    fab = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    mp = cu.CUmulticastObjectProp()
    mp.numDevices = 2
    mp.handleTypes = fab
    exhausted = {int(cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY)}
    for name in ("CUDA_ERROR_INSUFFICIENT_RESOURCES", "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"):
        if hasattr(cu.CUresult, name):
            exhausted.add(int(getattr(cu.CUresult, name)))
    made, err, code = [], None, None
    try:
        r = cu.cuMulticastGetGranularity(
            mp, cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED
        )
        if int(r[0]) != 0:
            code, err = int(r[0]), f"cuMulticastGetGranularity {r[0]!r}"
            raise RuntimeError(err)
        mp.size = int(r[1])
        for _ in range(PROBE_N):
            r = cu.cuMulticastCreate(mp)
            if int(r[0]) != 0:
                code, err = int(r[0]), f"cuMulticastCreate {r[0]!r}"
                raise RuntimeError(err)
            made.append(r[1])
            r = cu.cuMulticastAddDevice(made[-1], dev)
            if int(r[0]) != 0:
                code, err = int(r[0]), f"cuMulticastAddDevice {r[0]!r}"
                raise RuntimeError(err)
    except RuntimeError:
        pass
    finally:
        for h in reversed(made):
            cu.cuMemRelease(h)
    host = socket.gethostname()
    ms = (time.time() - t0) * 1e3
    if err is not None and code in exhausted:
        _log(
            f"rack multicast exhausted: host {host} device {dev}: {len(made)} of {PROBE_N} probe multicast objects "
            f"before {err} (MUSESPARK_OPEN_MCAST_GUARD); exiting",
            error=True,
        )
        raise RuntimeError(f"rack multicast exhausted on {host} device {dev}: {err}")
    if err is not None:
        _state["probe"] = f"inconclusive: {len(made)} of {PROBE_N}, {err}"
        _log(
            f"multicast probe not conclusive on {host} device {dev} ({len(made)} of {PROBE_N} "
            f"objects, {err}); going on",
            warn=True,
        )
        return
    _state["probe"] = f"ok: {PROBE_N} objects in {ms:.0f} ms"
    _log(
        f"multicast probe: {PROBE_N} fabric multicast objects created / added / released on {host} device {dev} in "
        f"{ms:.0f} ms"
    )


def _release(reason: str) -> None:
    if _state["released"]:
        return
    _state["released"] = True
    items = list(_sparse)

    def work():
        for mc in items:
            try:
                mc.close()
            except Exception:  # noqa: BLE001
                pass

    t = threading.Thread(target=work, name="mcast_release", daemon=True)
    t.start()
    t.join(RELEASE_S)
    _log(
        f"multicast objects on this rank: {total()} ({_counts}); {len(items)} SparseMcast closed at {reason}"
        f"{'' if not t.is_alive() else ' (release still running after the time bound)'}"
    )


def _on_term(signum, frame):
    try:
        _release("SIGTERM")
    finally:
        prev = _state["prev_term"]
        if callable(prev):
            prev(signum, frame)
        else:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)


def _watch() -> None:
    while True:
        time.sleep(30.0)
        n = total()
        if n != _state["logged"]:
            _state["logged"] = n
            _log(f"multicast objects on this rank: {n} ({dict(_counts)})")


def install() -> None:
    """Count every ``_make_mnnvl_mcast_buffer`` allocation, start the count logger, hook exit and SIGTERM."""
    if not ENABLED or _state["installed"]:
        return
    _state["installed"] = True
    try:
        from tensorrt_llm._torch.distributed import ops as _ops

        inner = _ops._make_mnnvl_mcast_buffer
        if not getattr(inner, "_mcast_guard", False):

            def _make_mnnvl_mcast_buffer(*args, **kwargs):
                buf = inner(*args, **kwargs)
                note("mnnvl", 1)
                return buf

            _make_mnnvl_mcast_buffer._mcast_guard = True
            _ops._make_mnnvl_mcast_buffer = _make_mnnvl_mcast_buffer
    except Exception as e:  # noqa: BLE001
        _log(f"multicast guard: counting not installed ({e!r})")
    atexit.register(_release, "exit")
    if threading.current_thread() is threading.main_thread():
        try:
            _state["prev_term"] = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_term)
        except Exception:  # noqa: BLE001
            pass
    threading.Thread(target=_watch, name="mcast_count", daemon=True).start()
