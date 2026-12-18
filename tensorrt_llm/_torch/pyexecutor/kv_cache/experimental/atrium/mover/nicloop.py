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
"""One-sided NIC transfers driven by a native thread (``_nicloop.cpp``), not by the interpreter.

Why: with NIXL's UCX backend a posted transfer advances only while its status is polled. Polled from Python
(``NicAgent.state``), each poll waits for the interpreter lock behind the process's other threads: one busy Python
thread cut a GPU's NIC landing rate by about half, three busy threads by an order of magnitude, and a DWDP context
process (its executor runs the forward eagerly from Python) landed far slower than a DEP rank. ``NativeNic`` is a
NIXL agent of its own whose transfers a native loop thread posts and polls; Python queues a job (its addresses are
copied) and reads the job's status word, both without touching NIXL.

It only initiates: peers keep reading and writing this process's memory through its Python ``NicAgent``s (whose
metadata the service distributes); this agent registers the same memory and loads the peers' metadata itself.
``post`` / ``state`` mirror ``NicAgent`` ("DONE", "PROC", "ERR").

Built at first use with the system C++ compiler against the image's NIXL (``TRTLLM_ATRIUM_NIXL_HOME``, default
/opt/nvidia/nvda_nixl) into TRTLLM_ATRIUM_NATIVE_DIR (default ~/.cache/atrium), once per source version.
"""

import collections
import ctypes
import glob
import hashlib
import os
import subprocess  # nosec B404
import tempfile
import threading
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..platform import topology

from .names import NATIVE_DIR_ENV
from .nic import REG_MAX, NicAgent

__all__ = ["NativeNic", "native_lib", "NATIVE_WHY"]

_LOCK = threading.Lock()
_LIB = None  # the loaded library, False when it cannot be built or loaded
NATIVE_WHY = ""
_I64P = ctypes.POINTER(ctypes.c_int64)


def native_lib():
    """The native loop's ctypes library, or None (``NATIVE_WHY`` says why)."""
    global _LIB, NATIVE_WHY
    with _LOCK:
        if _LIB is not None:
            return _LIB or None
        _LIB = False
        try:
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_nicloop.cpp")
            code = open(src, "rb").read()
            home = os.environ.get("TRTLLM_ATRIUM_NIXL_HOME", "/opt/nvidia/nvda_nixl")
            libdirs = sorted(set(os.path.dirname(p) for p in glob.glob(os.path.join(home, "lib*", "**", "libnixl.so"),
                                                                         recursive=True)))
            if not libdirs:
                raise RuntimeError(f"no libnixl.so under {home}")
            d = os.environ.get(NATIVE_DIR_ENV) or os.path.join(os.path.expanduser("~"), ".cache", "atrium")
            os.makedirs(d, exist_ok=True)
            tag = hashlib.sha256(code + home.encode()).hexdigest()[:12]
            so = os.path.join(d, f"atrium_nicloop_{tag}.so")
            if not os.path.exists(so):
                fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
                os.close(fd)
                cxx = os.environ.get("CXX", "g++")
                cmd = [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-o", tmp, src, f"-I{home}/include"]
                for ld in libdirs:
                    cmd += [f"-L{ld}", f"-Wl,-rpath,{ld}"]
                cmd += ["-lnixl", "-lpthread"]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if r.returncode != 0:
                    os.unlink(tmp)
                    raise RuntimeError(f"{cxx} failed: {r.stderr.strip()[-600:]}")
                os.replace(tmp, so)  # (atomic: the node's other processes see the whole file or none)
            lib = ctypes.CDLL(so)  # (CDLL: every call releases the interpreter lock)
            lib.nl_error.restype = ctypes.c_char_p
            lib.nl_create.restype = ctypes.c_void_p
            lib.nl_create.argtypes = [ctypes.c_char_p] * 4
            lib.nl_register.restype = ctypes.c_int
            lib.nl_register.argtypes = [ctypes.c_void_p, ctypes.c_int, _I64P, _I64P, ctypes.c_int, ctypes.c_int]
            lib.nl_metadata.restype = ctypes.c_int64
            lib.nl_metadata.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
            lib.nl_load.restype = ctypes.c_int
            lib.nl_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64, ctypes.c_char_p, ctypes.c_int]
            lib.nl_post.restype = ctypes.c_int64
            lib.nl_post.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int64,
                                    ctypes.c_int, ctypes.c_int64, _I64P, _I64P, _I64P, ctypes.c_int64]
            lib.nl_state.restype = ctypes.c_int
            lib.nl_state.argtypes = [ctypes.c_void_p, ctypes.c_int64]
            lib.nl_stats.restype = ctypes.c_int64
            lib.nl_stats.argtypes = [ctypes.c_void_p, _I64P, ctypes.c_int]
            lib.nl_destroy.restype = None
            lib.nl_destroy.argtypes = [ctypes.c_void_p]
            _LIB = lib
            NATIVE_WHY = f"native ({so})"
            return lib
        except Exception as exc:  # noqa: BLE001 - the caller keeps the Python NicAgent path
            NATIVE_WHY = f"unavailable ({exc!r})"
            return None


def _p(a: np.ndarray):
    return a.ctypes.data_as(_I64P)


class NativeNic:
    """A NIXL agent on ``net_devices`` whose transfers a native thread posts and polls. Raises RuntimeError when the
    library cannot be built or the agent not created (the caller keeps the Python path)."""

    def __init__(self, name: str, net_devices: str, tls: Optional[str] = None):
        lib = native_lib()
        if lib is None:
            raise RuntimeError(f"native NIC loop {NATIVE_WHY}")
        self.lib = lib
        self.name = name
        tls = tls or os.environ.get("TRTLLM_ATRIUM_NIC_TLS", "rc,cuda_copy,self")
        gid = topology.ucx_gid_index(net_devices)
        self.h = lib.nl_create(name.encode(), tls.encode(), net_devices.encode(), gid.encode())
        if not self.h:
            raise RuntimeError(f"native NIC agent {name}: {lib.nl_error().decode()}")
        self.env = {"UCX_TLS": tls, "UCX_NET_DEVICES": net_devices, "UCX_IB_GID_INDEX": gid}
        self._peers: Dict[str, str] = {}  # peer key -> remote agent name
        self._vram_bounds = np.empty(0, np.int64)  # (rows are cut where NicAgent cuts them: NIXL refuses a row that
        self.errors = 0                            #  spans two registrations)
        self.last_error = 0
        self._ended: "collections.OrderedDict[int, str]" = collections.OrderedDict()

    def register(self, rows: Sequence[Tuple[int, int]], kind: str, device: int = 0) -> None:
        rows = [(int(a), int(n)) for a, n in rows if int(n) > 0]
        if any(n > REG_MAX for _, n in rows):
            raise ValueError(f"NIC registration above {REG_MAX} B")
        if not rows:
            return
        a = np.asarray([x for x, _ in rows], np.int64)
        n = np.asarray([y for _, y in rows], np.int64)
        if self.lib.nl_register(self.h, 1 if kind == "VRAM" else 0, _p(a), _p(n), int(a.size), int(device)) != 0:
            raise RuntimeError(f"native NIC agent {self.name}: {kind} registration failed")
        if kind == "VRAM":
            self._vram_bounds = np.unique(np.concatenate([self._vram_bounds, a, a + n]))

    def connect(self, key: str, meta: bytes) -> str:
        """The peer's agent (its metadata blob loaded once per key): the remote agent's name."""
        name = self._peers.get(key)
        if name is None:
            out = ctypes.create_string_buffer(512)
            if self.lib.nl_load(self.h, bytes(meta), len(meta), out, 512) != 0:
                raise RuntimeError(f"native NIC agent {self.name}: loading peer {key} failed")
            name = self._peers[key] = out.value.decode()
        return name

    def post(self, op: str, local: Tuple[np.ndarray, np.ndarray], local_kind: str, local_device: int,
             remote: np.ndarray, remote_kind: str, peer: str, remote_device: int = 0, remote_bounds=None) -> int:
        """Queue ``op`` ("READ": remote -> local, "WRITE": local -> remote) of rows; returns the job id (``state``).
        Rows are cut at this agent's VRAM registration bounds and at ``remote_bounds``, as NicAgent.post cuts them."""
        la = np.asarray(local[0], np.int64)
        ln = np.asarray(local[1], np.int64)
        ra = np.asarray(remote, np.int64)
        if local_kind == "VRAM":
            la, ra, ln = NicAgent._cut(la, ra, ln, self._vram_bounds, True)
        if remote_bounds is not None and len(remote_bounds):
            la, ra, ln = NicAgent._cut(la, ra, ln, np.asarray(remote_bounds, np.int64), False)
        la, ln, ra = (np.ascontiguousarray(x, np.int64) for x in (la, ln, ra))
        jid = self.lib.nl_post(self.h, 1 if op.upper() == "WRITE" else 0, peer.encode(),
                               1 if local_kind == "VRAM" else 0, int(local_device),
                               1 if remote_kind == "VRAM" else 0, int(remote_device),
                               _p(la), _p(ra), _p(ln), int(la.size))
        return int(jid)

    def state(self, h: int) -> str:
        """"DONE", "PROC" or "ERR". The native side forgets a job once its end was read; the end is kept here (the
        last 4,096) so that a handle may be asked again, as NicAgent allows."""
        h = int(h)
        end = self._ended.get(h)
        if end is not None:
            return end
        st = self.lib.nl_state(self.h, h)
        if st == 0:
            return "PROC"
        if st == 1:
            end = "DONE"
        else:
            self.errors += 1
            self.last_error = int(st)  # (-1xx createXferReq, -2xx postXferReq, -3xx in flight; xx = -nixl_status_t)
            end = "ERR"
        self._ended[h] = end
        if len(self._ended) > 4096:
            self._ended.popitem(last=False)
        return end

    def stats(self) -> Dict[str, int]:
        out = np.zeros(5, np.int64)
        self.lib.nl_stats(self.h, _p(out), 5)
        return dict(zip(("posted", "done", "failed", "polls", "max_inflight"), (int(x) for x in out)))

    def close(self) -> None:
        if self.h:
            self.lib.nl_destroy(self.h)
            self.h = None
