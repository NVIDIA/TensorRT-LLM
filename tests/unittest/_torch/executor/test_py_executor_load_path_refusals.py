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
"""The load path's switches refuse at start when they cannot take effect, on CPU.

What matters: a switch set to 1 never silently does nothing. On an image whose KVCacheManagerV2 wrapper lacks the
in-pass admission and the held block commits (kv_cache_manager_v2.py is built into the image, never overlaid) in-pass
loads and the unified pool's landed-after-H2D mode refuse to start, naming the image that has them; a configuration
that rules in-pass loads out refuses them (one WARNING line, a flag on the context pool's stats line through the
connector worker) and with them the switches that work only through them (TRTLLM_KV_CONNECTOR_IN_PASS_WHEN_BUSY,
TRTLLM_KV_CONNECTOR_FETCH_AT_BIND); with every switch off nothing is refused.
"""

import sys
from types import MethodType, SimpleNamespace

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as pe
from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as lg
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

SWITCHES = (lg.IN_PASS_LOADS_ENV, lg.IN_PASS_WHEN_BUSY_ENV, lg.FETCH_AT_BIND_ENV)


class Worker:
    def __init__(self):
        self.refused = []
        self.gate = None

    def in_pass_load_refusals(self):
        return []

    def set_landing_gate(self, gate):
        self.gate = gate

    def note_refused_switch(self, env, reasons, fallback):
        self.refused.append(env)


class Connector:
    prefix_reservations_enabled = True

    def __init__(self):
        self.worker = Worker()
        self.gate = None

    def set_landing_gate(self, gate):
        self.gate = gate

    def before_graph_replay(self):
        pass


class Scheduler:
    def __init__(self):
        self.cap = None

    def enable_in_pass_loads(self, cap):
        self.cap = cap


class HeldCommitsWrapper:
    """What the wrapper of an image with them has (an earlier KV cache manager branch)."""

    def try_admit_early_prefix_load(self, req, max_inflight, in_pass=False):
        return False

    @staticmethod
    def commit_held(req):
        return False

    def commit_held_context(self, req):
        pass


class PlainWrapper:
    """The wrapper of an image without them."""

    def try_admit_early_prefix_load(self, req, max_inflight):
        return False


@pytest.fixture
def env(monkeypatch):
    for name in SWITCHES + ("TRTLLM_KV_POOL",):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pe, "make_gate", lambda **kw: SimpleNamespace(**kw))
    return monkeypatch


def executor(manager, **attrs):
    ex = SimpleNamespace(
        kv_connector_manager=Connector(),
        _kv_connector_moves_kv=True,
        enable_attention_dp=True,
        _parked_load_dispatch=True,
        dist=SimpleNamespace(pp_size=1),
        scheduler=Scheduler(),
        model_engine=SimpleNamespace(_torch_compile_enabled=False),
        kv_cache_manager=manager,
    )
    vars(ex).update(attrs)
    for name in (
        "_init_in_pass_loads",
        "_refuse_switch",
        "_refuse_in_pass_dependents",
        "_check_pool_verdict_holds",
        "_landing_hang",
    ):
        setattr(ex, name, MethodType(getattr(PyExecutor, name), ex))
    return ex


def test_in_pass_loads_start_on_the_image_with_the_held_commits(env):
    env.setenv(lg.IN_PASS_LOADS_ENV, "1")
    ex = executor(HeldCommitsWrapper())
    ex._init_in_pass_loads()
    assert ex._landing_gate is not None and ex.scheduler.cap == 2
    assert ex.kv_connector_manager.worker.refused == []


def test_in_pass_loads_refuse_to_start_on_an_image_without_them(env):
    env.setenv(lg.IN_PASS_LOADS_ENV, "1")
    ex = executor(PlainWrapper())
    with pytest.raises(
        RuntimeError, match="held-commits-cpp.*try_admit_early_prefix_load\\(in_pass=\\)"
    ):
        ex._init_in_pass_loads()
    assert ex.scheduler.cap is None and ex.kv_connector_manager.gate is None


def test_a_configuration_that_rules_in_pass_loads_out_refuses_them_and_their_dependents(env):
    for name in SWITCHES:
        env.setenv(name, "1")
    ex = executor(
        PlainWrapper(), enable_attention_dp=False
    )  # refused before the image is looked at
    ex._init_in_pass_loads()
    assert ex._landing_gate is None and ex.scheduler.cap is None
    assert ex.kv_connector_manager.worker.refused == list(SWITCHES)


def test_the_dependents_alone_are_refused(env):
    env.setenv(lg.FETCH_AT_BIND_ENV, "1")
    ex = executor(HeldCommitsWrapper())
    ex._init_in_pass_loads()
    assert ex._landing_gate is None and ex.kv_connector_manager.worker.refused == [
        lg.FETCH_AT_BIND_ENV
    ]


def test_nothing_is_refused_with_every_switch_off(env):
    ex = executor(PlainWrapper())
    ex._init_in_pass_loads()
    ex._check_pool_verdict_holds()
    assert ex._landing_gate is None and ex.kv_connector_manager.worker.refused == []


@pytest.mark.parametrize("landed_after_h2d", [False, True])
@pytest.mark.parametrize("wrapper", [HeldCommitsWrapper, PlainWrapper])
def test_the_pools_landed_after_h2d_mode_refuses_to_start_without_the_held_commits(
    env, wrapper, landed_after_h2d
):
    env.setenv("TRTLLM_KV_POOL", "unique")
    ctx_side = SimpleNamespace(active=lambda: SimpleNamespace(landed_after_h2d=landed_after_h2d))
    env.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side", ctx_side)
    import tensorrt_llm._torch.pyexecutor.kv_pool as kv_pool_package

    env.setattr(kv_pool_package, "ctx_side", ctx_side, raising=False)
    ex = executor(wrapper())
    if landed_after_h2d and wrapper is PlainWrapper:
        with pytest.raises(RuntimeError, match="landed-after-H2D.*held-commits-cpp.*commit_held"):
            ex._check_pool_verdict_holds()
    else:
        ex._check_pool_verdict_holds()
