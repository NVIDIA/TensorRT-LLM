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
"""The return path CTX thread binds the rank's device and survives a failing item (CPU, host build of the engines).

A failure while serving one READY (a lookup, a destination take that runs a worker allocation, a
destination ready-event query, the engine itself) fails that flow only: its writer is answered, the
destination or the record goes back to the core, and the next return is served.
"""

import os
import sys
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from return_path_fakes import (  # noqa: E402,F401
    host_engine,
    needs_engine,
    records,
    transport_return_path,
    wait_poll,
)
from test_return_path import _Rig  # noqa: E402

pytestmark = pytest.mark.cpu_only


class _CuError(Exception):
    """Stands in for a native CUDA error type that is neither RuntimeError nor ValueError."""


def _wait_for(pred, timeout=5.0):
    t0 = time.monotonic()
    while not pred() and time.monotonic() - t0 < timeout:
        time.sleep(0.002)
    return pred()


def _lands_after(rig, rid, writers=None):
    ref = rig.add(rid, writers=writers)
    rig.submit(rid, writers=writers)
    res = wait_poll(rig.ctx, 1)
    assert [(r[0], r[1]) for r in res] == [(rid, records.CtxStatus.DONE)]
    assert np.array_equal(rig.ctx_mem, ref)


@needs_engine
@pytest.mark.parametrize("where", ["lookup", "take"])
def test_error_without_destination_drops_and_tells_the_core(where):
    rig = _Rig(n_gen=2)
    try:
        rig.add(401)
        raises = rig.ctx_core.lookup_raises if where == "lookup" else rig.ctx_core.take_raises
        raises[401] = _CuError("CUDA_ERROR_INVALID_CONTEXT")
        rig.submit(401)
        for core in rig.gen_cores:
            assert core.wait(1)
            assert core.answers == [(401, 0, int(records.Answer.DROPPED))]
        assert _wait_for(lambda: len(rig.ctx_core.transport_errors) == 2)
        assert rig.ctx_core.transport_errors == [(401, "return_path_ctx_error")] * 2
        st = rig.ctx.stats()
        assert st["ctx_thread_errors"] == 2 and st["ctx_error_drops"] == 2
        assert not rig.ctx.ctx_inflight(401)
        # The thread still serves: the next return lands.
        _lands_after(rig, 402)
    finally:
        rig.close()


class _ReadyQueryRaises:
    def __init__(self, rid, ordinals):
        self.rid = rid
        self.ordinals = list(ordinals)

    def all_ready(self):
        raise _CuError("cuEventQuery: CUDA_ERROR_ILLEGAL_ADDRESS")


@needs_engine
def test_error_with_a_held_destination_fails_it_back_to_the_core():
    rig = _Rig(n_gen=1)
    try:
        rig.add(411)
        take = rig.ctx_core.ctx_take_destination
        rig.ctx_core.ctx_take_destination = lambda rid, ords, rr, pr: (
            _ReadyQueryRaises(rid, ords) if rid == 411 else take(rid, ords, rr, pr)
        )
        rig.submit(411)
        res = wait_poll(rig.ctx, 1)
        assert [(r[0], r[1]) for r in res] == [(411, records.CtxStatus.FAILED)]
        assert isinstance(res[0][2], _ReadyQueryRaises)  # the destination goes back to the core
        assert rig.gen_cores[0].wait(1)
        assert rig.gen_cores[0].answers == [(411, 0, int(records.Answer.DROPPED))]
        assert rig.ctx_core.transport_errors == []  # the engine's FAILED report carries it
        assert rig.ctx.stats()["ctx_thread_errors"] == 1
        assert not rig.ctx.ctx_inflight(411)
        _lands_after(rig, 412)
    finally:
        rig.close()


@needs_engine
def test_loop_survives_an_engine_error():
    rig = _Rig(n_gen=1)
    try:
        native = rig.ctx.native_ctx
        orig = native.next_event
        fired = []

        def next_event(timeout_ms):
            if not fired:
                fired.append(1)
                raise _CuError("engine")
            return orig(timeout_ms)

        native.next_event = next_event
        assert _wait_for(lambda: rig.ctx.stats().get("ctx_thread_errors", 0) == 1)
        _lands_after(rig, 421, writers=1)
    finally:
        rig.close()


def test_binds_the_rank_device(monkeypatch):
    calls = []
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(set_device=calls.append))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    t = object.__new__(transport_return_path.ReturnPathTransport)
    t._cuda, t.device_id = True, 3
    t._bind_device()
    assert calls == [3]
    t._cuda = False
    t._bind_device()
    assert calls == [3]
