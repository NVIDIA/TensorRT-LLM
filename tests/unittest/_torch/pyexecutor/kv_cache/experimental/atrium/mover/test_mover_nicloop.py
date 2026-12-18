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
"""The native NIC loop (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nicloop) and its opt-in use by the TensorRT-LLM backend.

The native library is replaced by a Python fake of its C ABI (no NIXL here): what these tests pin is the wrapper's
contract with the rank -- NicAgent's post / state, rows cut where NicAgent cuts them, a job's end readable more than
once -- and the backend's routing: with TRTLLM_ATRIUM_NIC_NATIVE=1 the transfers into this GPU's pools go to the
native agents (both rails when striped), without it nothing changes.
"""
import ctypes
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nicloop as NL  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import Striped  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.slots import SlotStore  # noqa: E402


def _arr(ptr, n):
    return np.ctypeslib.as_array(ptr, shape=(int(n),)).copy() if n else np.empty(0, np.int64)


class FakeLib:
    """The C ABI of _nicloop.cpp in Python: jobs end when the test says so."""

    def __init__(self):
        self.jobs = {}  # id -> dict(rows, op, remote, state)
        self.next = 1
        self.regs = []
        self.loaded = []

    def nl_error(self):
        return b""

    def nl_create(self, name, tls, devices, gid):
        return 1

    def nl_register(self, h, kind, addrs, lens, n, dev):
        self.regs.append((kind, _arr(addrs, n), _arr(lens, n), dev))
        return 0

    def nl_load(self, h, blob, n, out, cap):
        self.loaded.append(bytes(blob))
        name = b"peer-" + bytes(blob)[:8]
        ctypes.memmove(out, name + b"\0", len(name) + 1)
        return 0

    def nl_post(self, h, op, remote, lkind, ldev, rkind, rdev, la, ra, ln, n):
        jid = self.next
        self.next += 1
        self.jobs[jid] = {"op": op, "remote": remote.decode(), "la": _arr(la, n), "ra": _arr(ra, n),
                          "ln": _arr(ln, n), "lkind": lkind, "rkind": rkind, "state": 0}
        return jid

    def nl_state(self, h, jid):
        j = self.jobs.get(int(jid))
        if j is None:
            return -999
        st = j["state"]
        if st != 0:
            del self.jobs[int(jid)]  # (forgotten once read, as the native side does)
        return st

    def nl_stats(self, h, out, n):
        return 5

    def nl_destroy(self, h):
        pass


@pytest.fixture
def lib(monkeypatch):
    fake = FakeLib()
    monkeypatch.setattr(NL, "native_lib", lambda: fake)
    return fake


def test_post_and_state_mirror_nicagent(lib):
    nn = NL.NativeNic("n", "rail0")
    peer = nn.connect("gen-0", b"META0123xyz")
    assert peer == "peer-META0123" and nn.connect("gen-0", b"other") == peer  # (loaded once per key)
    h = nn.post("READ", (np.array([1 << 20, 3 << 20]), np.array([1 << 20, 1 << 20])), "VRAM", 0,
                np.array([5 << 20, 9 << 20]), "DRAM", peer)
    j = lib.jobs[h]
    assert j["op"] == 0 and j["remote"] == peer and j["lkind"] == 1 and j["rkind"] == 0
    assert nn.state(h) == "PROC"
    j["state"] = 1
    assert nn.state(h) == "DONE" and nn.state(h) == "DONE"  # (the end is kept for a second read)
    h2 = nn.post("WRITE", (np.array([0]), np.array([4096])), "VRAM", 0, np.array([0]), "DRAM", peer)
    lib.jobs[h2]["state"] = -304  # (failed in flight: NIXL_ERR_NOT_FOUND)
    assert nn.state(h2) == "ERR" and nn.last_error == -304 and nn.errors == 1 and nn.state(h2) == "ERR"


def test_rows_are_cut_at_registration_bounds(lib):
    """A row that spans two VRAM registrations, or two of the remote's, is cut there (NIXL refuses it whole)."""
    nn = NL.NativeNic("n", "rail0")
    base = 1 << 30
    nn.register([(base, 2 << 20), (base + (2 << 20), 2 << 20)], "VRAM", 0)
    h = nn.post("READ", (np.array([base + (1 << 20)]), np.array([2 << 20])), "VRAM", 0, np.array([7 << 20]), "DRAM",
                "p", remote_bounds=[(8 << 20) - 4096])
    j = lib.jobs[h]
    assert j["ln"].sum() == 2 << 20 and j["ln"].size == 3  # (cut at the local bound and at the remote one)
    o = np.argsort(j["la"])
    la, ra, ln = j["la"][o], j["ra"][o], j["ln"][o]
    assert (la[1:] - la[:-1] == ln[:-1]).all() and (ra - la == (7 << 20) - base - (1 << 20)).all()


class _Agent:
    """A Python NicAgent stand-in (post / state / connect), recording what it was asked."""

    def __init__(self, name):
        self.name, self.posts, self.env = name, [], {"UCX_NET_DEVICES": name}

    def connect(self, key, meta):
        return f"{self.name}:{key}"

    def post(self, op, local, lk, ld, remote, rk, peer, **kw):
        self.posts.append((op, int(np.sum(local[1]))))
        return len(self.posts)

    def state(self, h):
        return "DONE"


def _backend(native):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend

    be = object.__new__(KvcmBackend)
    be.nic, be.nic2 = _Agent("py1"), _Agent("py2")
    be.nic_native = native
    be.device = 0
    be.nic_stripe_bytes = 1 << 20
    be.nic_striped = be.nic_stripe_errors = 0
    return be


def _vram_peer(n):
    return {"owner": "ctx-peer", "nic": b"m1", "nic2": b"m2",
            "vram": {"device": 0, "groups": {0: [[1 << 40, 1 << 20]]}, "num_slots": {0: n}}}


def test_backend_routes_gpu_transfers_to_the_native_agents_when_on():
    """With native agents, a read into this GPU's pools is posted on them (both rails when striped) and polled
    through them; the Python agents get nothing."""
    store = SlotStore("gpu", 0, {0: ((1 << 32, 1 << 20),)}, {0: 64})
    n1, n2 = _Agent("n1"), _Agent("n2")
    be = _backend((n1, n2))
    h = be.nic_transfer("read", store, {0: np.arange(8)}, _vram_peer(64), {0: np.arange(8)})
    assert isinstance(h, Striped) and len(n1.posts) == 1 and len(n2.posts) == 1
    assert not be.nic.posts and not be.nic2.posts
    assert be.nic_state(h) == "DONE"
    h = be.nic_transfer("read", store, {0: np.arange(1)}, _vram_peer(64), {0: np.arange(1)})  # (below the stripe)
    assert isinstance(h, Striped) and len(n1.posts) == 2 and be.nic_state(h) == "DONE"


def test_backend_without_native_agents_is_unchanged():
    store = SlotStore("gpu", 0, {0: ((1 << 32, 1 << 20),)}, {0: 64})
    be = _backend(None)
    h = be.nic_transfer("read", store, {0: np.arange(1)}, _vram_peer(64), {0: np.arange(1)})
    assert h == 1 and len(be.nic.posts) == 1  # (the Python agent's own handle, as before)
    h = be.nic_transfer("read", store, {0: np.arange(8)}, _vram_peer(64), {0: np.arange(8)})
    assert isinstance(h, Striped) and len(be.nic.posts) == 2 and len(be.nic2.posts) == 1


def test_native_agents_open_only_when_asked(monkeypatch, lib):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.backend import KvcmBackend

    be = object.__new__(KvcmBackend)
    be.nic, be.nic2, be.device = _Agent("py1"), _Agent("py2"), 0
    be._open_native_nic("ctx-x", 1, [(1 << 30, 1 << 20)])
    n1, n2 = be.nic_native
    assert n1.env["UCX_NET_DEVICES"] == "rdma_vf_rail1:1" and n2.env["UCX_NET_DEVICES"] == "rdma_vf_rail0:1"
    assert [r[0] for r in lib.regs] == [1, 1] and "native" in be.nic_native_why
    monkeypatch.setattr(NL, "native_lib", lambda: None)
    be2 = object.__new__(KvcmBackend)
    be2.nic, be2.nic2, be2.device = _Agent("py1"), None, 0
    be2._open_native_nic("ctx-y", 0, [(1 << 30, 1 << 20)])
    assert be2.nic_native is None and "Python agents" in be2.nic_native_why
