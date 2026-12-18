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
"""The executor's hook sub-timers (TLLM_HOST_PHASE_TIMING), on CPU: inert without the host phase timer (a shared
no-op context, the connector's per-layer hooks untimed and unchanged); with it, each hook a named sub-timer of the
current iteration, the per-layer hooks under "layer_hooks"."""

from types import SimpleNamespace

import tensorrt_llm._torch.pyexecutor.py_executor as pe
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager


class Timer:
    def __init__(self):
        self.subs = []

    def sub(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                timer.subs.append(name)

            def __exit__(self, *exc):
                return False

        return _Ctx()


def test_without_the_timer_a_hook_runs_in_the_shared_no_op_context():
    assert pe._host_sub(SimpleNamespace(_ht_cur=None), "start_batch") is pe._NO_SUB
    assert (
        pe._host_sub(SimpleNamespace(), "start_batch") is pe._NO_SUB
    )  # an executor stand-in: no timer
    timer = Timer()
    with pe._host_sub(SimpleNamespace(_ht_cur=timer), "start_batch"):
        pass
    assert timer.subs == ["start_batch"]


def test_the_connector_s_per_layer_hooks_are_timed_only_with_the_timer(monkeypatch):
    import torch

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: None
    )  # the hooks only pass the stream on
    calls = []
    worker = SimpleNamespace(
        wait_for_layer_load=lambda idx, stream: calls.append(("load", idx)),
        save_kv_layer=lambda idx, stream: calls.append(("save", idx)),
    )
    manager = SimpleNamespace(worker=worker, _landing_open=None, host_timer=None)
    manager._layer_pre_hook = lambda module: KvCacheConnectorManager._layer_pre_hook(
        manager, module
    )
    module = SimpleNamespace(layer_idx=7)
    KvCacheConnectorManager.layer_pre_hook(manager, module)
    KvCacheConnectorManager.layer_post_hook(manager, module)
    assert calls == [("load", 7), ("save", 7)]
    manager.host_timer = Timer()
    KvCacheConnectorManager.layer_pre_hook(manager, module)
    KvCacheConnectorManager.layer_post_hook(manager, module)
    assert calls[2:] == [("load", 7), ("save", 7)] and manager.host_timer.subs == [
        "layer_hooks",
        "layer_hooks",
    ]


def test_the_batch_start_s_pieces_are_timed_in_order_and_run_as_before(monkeypatch):
    """start_batch's pieces under their own sub-timers (tickets, take, metadata, dispatched, start_load, hold, close),
    the calls and their order unchanged, with and without the timer."""
    import torch

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")
    for timer in (None, Timer()):
        calls = []
        manager = SimpleNamespace(
            issue_landing_tickets=lambda batch: calls.append("tickets"),
            take_scheduled_requests_pending_load=lambda batch: calls.append("take"),
            handle_metadata=lambda: calls.append("metadata"),
            mark_prefix_loads_dispatched=lambda: calls.append("dispatched"),
            worker=SimpleNamespace(
                start_load_kv=lambda stream: calls.append(("start_load", stream))
            ),
            close_landing_pass=lambda: calls.append("close"),
        )
        executor = SimpleNamespace(
            _kv_connector_moves_kv=True,
            _in_pass_gate=object(),
            kv_connector_manager=manager,
            _pending_adp_dummy_request=None,
            _ht_cur=timer,
            _kv_pool_hold_verdicts=lambda: calls.append("hold"),
        )
        pe.PyExecutor._kv_connector_start_batch(executor, SimpleNamespace(num_context_requests=0))
        assert calls == [
            "tickets",
            "take",
            "metadata",
            "dispatched",
            ("start_load", "stream"),
            "hold",
            "close",
        ]
        if timer is not None:
            assert timer.subs == [
                "start_batch.tickets",
                "start_batch.take",
                "start_batch.metadata",
                "start_batch.dispatched",
                "start_batch.start_load",
                "start_batch.hold",
                "start_batch.close",
            ]


def test_the_store_worker_takes_the_timer_for_its_page_wait_snapshots():
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.worker import (
        MooncakeStoreConnectorWorker,
    )

    assert (
        MooncakeStoreConnectorWorker.host_timer is None
    )  # off: no clock read around the snapshots
    import inspect

    src = inspect.getsource(MooncakeStoreConnectorWorker)
    assert 'timer.note_sub("load.page_waits"' in src


def test_forward_subs_split_the_layer_hooks_and_are_off_by_default(monkeypatch):
    """TLLM_HOST_PHASE_FORWARD_SUBS: with the switch, each per-layer hook's half is a sub-timer of its own inside
    "layer_hooks" (pre: the load wait; post: the save); without it, "layer_hooks" alone, as before. The executor's
    forward pieces use the same switch (_forward_sub: the shared no-op context when off)."""
    import torch

    import tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector as kcc

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    calls = []
    worker = SimpleNamespace(
        wait_for_layer_load=lambda idx, stream: calls.append(("load", idx)),
        save_kv_layer=lambda idx, stream: calls.append(("save", idx)),
    )
    manager = SimpleNamespace(worker=worker, _landing_open=None, host_timer=Timer())
    manager._layer_pre_hook = lambda module: KvCacheConnectorManager._layer_pre_hook(
        manager, module
    )
    module = SimpleNamespace(layer_idx=3)
    assert (
        kcc._FORWARD_SUBS is False and pe._FORWARD_SUBS is False
    )  # off unless the environment says 1
    timer = Timer()
    assert pe._forward_sub(SimpleNamespace(_ht_cur=timer), "forward.model") is pe._NO_SUB
    monkeypatch.setattr(kcc, "_FORWARD_SUBS", True)
    monkeypatch.setattr(pe, "_FORWARD_SUBS", True)
    KvCacheConnectorManager.layer_pre_hook(manager, module)
    KvCacheConnectorManager.layer_post_hook(manager, module)
    assert calls == [("load", 3), ("save", 3)]
    assert manager.host_timer.subs == [
        "layer_hooks",
        "layer_hooks.pre",
        "layer_hooks",
        "layer_hooks.post",
    ]
    with pe._forward_sub(SimpleNamespace(_ht_cur=timer), "forward.model"):
        pass
    assert timer.subs == ["forward.model"]
