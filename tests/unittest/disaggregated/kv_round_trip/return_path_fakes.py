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
"""Loader of the kv_round_trip package, the host test engine and core fakes for the return path transport tests.

The host engine is the engine source built without CUDA (the copies are memcpy) and with the fault hooks
(``-DRETURN_PATH_TESTING``), compiled once per test process into a pytest temporary directory by the ``host_engine``
fixture, which registers it with ``return_path_native.use_host_library``; ``needs_engine`` marks a test that drives it.

The return path transport talks to the cores only through their thread-safe API (``ctx_away_lookup``,
``ctx_take_destination``, ``ctx_request_destination``, ``ctx_build_return_meta`` on the context side,
``gen_answer`` on the generation side), so a fake of that surface drives it without KVCacheManagerV2.
"""

import importlib
import os
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

try:
    import zmq  # noqa: F401  (provides libzmq when the system has none)

    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False


def load_kv_round_trip():
    try:
        return importlib.import_module("tensorrt_llm._torch.disaggregation.native.kv_round_trip")
    except (ImportError, OSError):
        here = os.path.dirname(os.path.abspath(__file__))
        native = os.path.join(
            here, "..", "..", "..", "..", "tensorrt_llm", "_torch", "disaggregation", "native"
        )
        sys.path.insert(0, os.path.abspath(native))
        try:
            return importlib.import_module("kv_round_trip")
        finally:
            sys.path.pop(0)


ROUND_TRIP_PKG = load_kv_round_trip()
records = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".records")
transport = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".transport")
return_path_native = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".return_path_native")
transport_return_path = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".transport_return_path")

ENGINE_SRC = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        *[os.pardir] * 4,
        "cpp",
        "tensorrt_llm",
        "executor",
        "cache_transmission",
        "kv_round_trip_return",
        "returnPathEngine.cpp",
    )
)
HOST_CXX = shutil.which("g++") or shutil.which("c++")
# A missing engine source is not a skip reason: the tests sit in the same tree as ``cpp/``, so
# ``build_host_engine`` fails instead of letting the engine suites read as green.
ENGINE_SKIP = pytest.mark.skipif(
    not HAVE_ZMQ or HOST_CXX is None,
    reason="needs pyzmq (libzmq) and a host C++ compiler",
)
_HOST_ENGINE: Dict[str, str] = {}


def build_host_engine(out_dir: str, testing: bool = True) -> str:
    """Compile the host build of the engine into ``out_dir``; ``testing`` adds the fault hooks."""
    if not os.path.isfile(ENGINE_SRC):
        raise FileNotFoundError(f"the return path engine source is missing: {ENGINE_SRC}")
    out = os.path.join(out_dir, "libtensorrt_llm_kv_round_trip_return_host.so")
    cmd = [HOST_CXX, "-O2", "-std=c++17", "-fPIC", "-shared"]
    cmd += ["-DRETURN_PATH_TESTING"] if testing else []
    cmd += ["-o", out, ENGINE_SRC, "-ldl", "-lpthread"]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"host engine build failed ({' '.join(cmd)}):\n{proc.stdout[-4000:]}")
    return out


@pytest.fixture(scope="session")
def host_engine(tmp_path_factory) -> str:
    """The host test engine, built once per process and registered for ``return_path_native.load(False)``."""
    path = _HOST_ENGINE.get("path")
    if path is None:
        path = _HOST_ENGINE["path"] = build_host_engine(
            str(tmp_path_factory.mktemp("round_trip_engine"))
        )
    return_path_native.use_host_library(path)
    return path


def needs_engine(fn):
    """Mark a test that drives the host engine: skipped without one, else built and registered first."""
    return ENGINE_SKIP(pytest.mark.usefixtures("host_engine")(fn))


class FakeDest:
    def __init__(self, rid: int, ordinals):
        self.rid = rid
        self.ordinals = list(ordinals)


class FakeCtxCore:
    """Context core surface. ``metas[(rid, gen_rank)]`` = (src_ptrs, dst_ptrs, sizes)."""

    def __init__(self, instance_rank: int = 0):
        self.instance_rank = instance_rank
        self.views: Dict[int, object] = {}
        self.metas: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.meta_fn = None  # (rid, gen_rank) -> (src, dst, sizes) when not in ``metas``
        self.busy: set = set()
        self.no_dest: set = set()
        # Failure injection: rid -> exception raised by the lookup / the destination take.
        self.lookup_raises: Dict[int, BaseException] = {}
        self.take_raises: Dict[int, BaseException] = {}
        self.transport_errors: List[Tuple[int, str]] = []
        self.peers_gone: List[Tuple[str, int, str]] = []  # (gen instance, gen rank, reason)
        self.dest_requests: List[int] = []
        self.lookups: List[Tuple[int, int]] = []
        self.lookup_deadlines: List[Tuple[int, int, int]] = []  # (rid, gen_rank, gen_deadline_ms)
        self.lock = threading.Lock()

    def add_return(self, rid: int, num_writers: int, n_blocks: int, lbv: int = 32):
        self.views[rid] = records.AwayView(
            rid=rid,
            ordinals=np.arange(n_blocks, dtype=np.int64),
            n_prompt_blocks=n_blocks,
            last_block_valid=lbv,
            gen_peer=None,
            num_writers=num_writers,
        )

    def ctx_away_lookup(self, gen_instance, rid, gen_rank, fa_digest, gen_deadline_ms=0):
        with self.lock:
            self.lookups.append((rid, gen_rank))
            self.lookup_deadlines.append((rid, gen_rank, gen_deadline_ms))
            if rid in self.lookup_raises:
                raise self.lookup_raises[rid]
            if rid in self.busy:
                return records.Lookup.BUSY
            v = self.views.get(rid)
            return records.Lookup.NONE if v is None else v

    def ctx_take_destination(self, rid, ordinals, require_ready, prefer_runs):
        if rid in self.take_raises:
            raise self.take_raises[rid]
        if rid in self.no_dest:
            return None
        return FakeDest(rid, ordinals)

    def ctx_transport_error(self, rid, detail):
        with self.lock:
            self.transport_errors.append((int(rid), detail))

    def ctx_peer_gone(self, gen_instance, gen_rank, reason):
        with self.lock:
            self.peers_gone.append((gen_instance, int(gen_rank), reason))

    def ctx_request_destination(self, rid, ordinals):
        with self.lock:
            self.dest_requests.append(rid)

    def ctx_build_return_meta(self, rid, gen_rank, dest):
        key = (rid, gen_rank)
        src, dst, sizes = (
            self.metas[key] if key in self.metas or self.meta_fn is None else self.meta_fn(*key)
        )
        return records.ReturnMeta(
            rid=rid,
            gen_rank=gen_rank,
            ordinals=np.asarray(dest.ordinals, np.int64),
            src_ptrs=src,
            dst_ptrs=dst,
            sizes=sizes,
            gen_device_id=0,
        )


class FakeGenCore:
    def __init__(self, instance_rank: int):
        self.instance_rank = instance_rank
        self.answers: List[Tuple[int, int, int]] = []
        self.lock = threading.Lock()

    def gen_answer(self, rid, ctx_rank, answer):
        with self.lock:
            self.answers.append((int(rid), int(ctx_rank), int(answer)))

    def wait(self, n: int, timeout: float = 10.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.lock:
                if len(self.answers) >= n:
                    return True
            time.sleep(0.002)
        return False


def wait_poll(ctx_transport, n: int, timeout: float = 10.0):
    out = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout and len(out) < n:
        out.extend(ctx_transport.ctx_poll())
        time.sleep(0.002)
    return out


def make_request(
    rid: int,
    gen_rank: int,
    n_blocks: int,
    ctx_instance: str = "ctx",
    ctx_ranks=(0,),
    deadline_ms: int = 0,
):
    peers = tuple(records.CtxPeer(ctx_instance, r, "tcp://unused") for r in ctx_ranks)
    return records.ReturnRequest(
        rid=rid,
        gen_instance="gen",
        gen_rank=gen_rank,
        n_prompt_tokens=n_blocks * 32 - 5,
        n_prompt_blocks=n_blocks,
        last_block_valid=27,
        fa_page_indices=np.arange(n_blocks, dtype=np.int64),
        fa_digest=0,
        ctx_peers=peers,
        reason="finished",
        deadline_ms=deadline_ms,
    )


def pp4_tep4_layout(
    n_blocks: int,
    gen_rank: int,
    stage: int,
    gen_base: int,
    ctx_base: int,
    frag: int = 512,
    layers_per_stage: int = 2,
    n_stages: int = 4,
    n_gen: int = 4,
    gen_perm: Optional[np.ndarray] = None,
    ctx_perm: Optional[np.ndarray] = None,
):
    """Fragment map of one (GEN rank, CTX stage) flow shaped like PP4 CTX <-> TEP4 GEN, scaled down.

    GEN slot: [layer (all stages)][K, V][this rank's heads] -> the stage's layers are one contiguous run of
    layers_per_stage * 2 * frag. CTX stage slot: [stage layer][K, V][all n_gen ranks' heads] -> this GEN rank's
    fragment lands at head slice gen_rank. ``gen_perm`` / ``ctx_perm`` map block ordinal -> page index.
    """
    gen_slot = n_stages * layers_per_stage * 2 * frag
    ctx_slot = layers_per_stage * 2 * n_gen * frag
    gp = (
        np.arange(n_blocks, dtype=np.int64)
        if gen_perm is None
        else np.asarray(gen_perm, np.int64)[:n_blocks]
    )
    cp = (
        np.arange(n_blocks, dtype=np.int64)
        if ctx_perm is None
        else np.asarray(ctx_perm, np.int64)[:n_blocks]
    )
    lk = np.arange(layers_per_stage * 2, dtype=np.int64)  # (layer, kv) inside the stage
    g_off = (stage * layers_per_stage * 2 + lk) * frag
    c_off = (lk * n_gen + gen_rank) * frag
    src = (gen_base + gp[:, None] * gen_slot + g_off[None, :]).reshape(-1)
    dst = (ctx_base + cp[:, None] * ctx_slot + c_off[None, :]).reshape(-1)
    ords = np.repeat(np.arange(n_blocks, dtype=np.int64), len(lk))
    return src, dst, np.full(src.size, frag, np.int64), ords, gen_slot, ctx_slot


def cfg(**kw):
    c = transport_return_path.ReturnPathConfig()
    c.bind_host = "127.0.0.1"
    c.stats_s = 1e9
    # The copy bound's watchdog ends the process: a test that holds a copy (or leaves one in doubt) must never
    # reach it unless it asks for it.
    c.copy_bound_s = 3600.0
    c.reuse_after_s = 3700.0
    for k, v in kw.items():
        setattr(c, k, v)
    return c


__all__ = [
    "ROUND_TRIP_PKG",
    "records",
    "transport",
    "return_path_native",
    "transport_return_path",
    "FakeDest",
    "FakeCtxCore",
    "FakeGenCore",
    "wait_poll",
    "make_request",
    "pp4_tep4_layout",
    "cfg",
    "SimpleNamespace",
]
