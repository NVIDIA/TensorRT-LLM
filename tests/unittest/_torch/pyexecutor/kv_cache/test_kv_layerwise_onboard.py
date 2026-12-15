# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layer-wise host-KV onboarding: the Python driver and its arming (RuntimeHooks.kv_layerwise_onboard).

- The driver issues a step's deferred copies once, waits per layer, and retires every event at
  the last target layer; it does nothing while nothing was deferred.
- Only a target manager with a host tier is armed, and only by a model that opts in; its context
  resumes then defer their copies, except those whose pages a transfer writes.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_layerwise_onboard as lw
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

pytestmark = pytest.mark.cpu_only


class FakeImpl:
    """The core's onboarding surface, recording calls."""

    def __init__(self, flushes: bool = True):
        self.flushes = flushes
        self.calls = []
        self.has_onboard_events = False

    def set_layerwise_onboard(self, enable, layer_groups):
        self.calls.append(("set", enable, layer_groups))

    def flush_onboard(self, stream):
        self.calls.append(("flush", stream))
        self.has_onboard_events = self.flushes
        return self.flushes

    def wait_layer_onboard(self, layer_id, stream):
        self.calls.append(("layer", layer_id, stream))

    def wait_all_onboard(self, stream):
        self.calls.append(("all", stream))
        self.has_onboard_events = False


@pytest.fixture(autouse=True)
def _not_capturing(monkeypatch):
    monkeypatch.setattr(lw.torch.cuda, "is_current_stream_capturing", lambda: False)


def _driver(impl, last=13, offsets=None):
    offsets = offsets if offsets is not None else {10: 0, 11: 1, 12: 2, 13: 3}
    return lw.LayerwiseOnboard(impl, offsets, last)


def _waits(impl):
    return [call for call in impl.calls if call[0] in ("layer", "all")]


def test_arming_asks_for_one_event_per_layer():
    impl = FakeImpl()
    _driver(impl)
    assert impl.calls == [("set", True, lw.LAYERWISE_ONBOARD_GROUPS)]


def test_idle_steps_reach_no_core_call():
    impl = FakeImpl()
    driver = _driver(impl)
    driver.flush(5)
    for layer in (10, 11, 12, 13):
        driver.wait_layer(layer, 5)
    assert impl.calls == [("set", True, lw.LAYERWISE_ONBOARD_GROUPS)]


def test_layers_wait_individually_and_the_last_target_layer_retires_all():
    impl = FakeImpl()
    driver = _driver(impl)
    driver.note_deferred()
    driver.flush(5)
    assert impl.calls[-1] == ("flush", 5)
    assert driver.pending and not driver.deferred
    for layer in (10, 11, 12):
        driver.wait_layer(layer, 5)
    assert _waits(impl) == [("layer", i, 5) for i in range(3)]
    driver.wait_layer(13, 5)
    assert _waits(impl)[-2:] == [("layer", 3, 5), ("all", 5)]
    assert not driver.pending
    # Later layers (a drafter's) and later steps cost nothing.
    driver.wait_layer(14, 5)
    driver.flush(5)
    assert len(_waits(impl)) == 5
    assert impl.calls.count(("flush", 5)) == 1


def test_a_layer_this_manager_does_not_hold_waits_for_nothing():
    impl = FakeImpl()
    driver = _driver(impl)
    driver.note_deferred()
    driver.flush(5)
    driver.wait_layer(99, 5)
    assert _waits(impl) == []


def test_a_resume_deferred_after_the_flush_is_issued_before_its_first_reader():
    impl = FakeImpl()
    driver = _driver(impl)
    driver.note_deferred()
    driver.wait_layer(10, 7)
    assert impl.calls[1:] == [("flush", 7), ("layer", 0, 7)]


def test_events_a_forward_left_behind_are_retired_by_the_next_flush():
    impl = FakeImpl()
    driver = _driver(impl)
    driver.note_deferred()
    driver.flush(5)
    driver.wait_layer(10, 5)  # the forward stopped before the last target layer
    driver.note_deferred()
    driver.flush(6)
    assert impl.calls[-2:] == [("all", 6), ("flush", 6)]


def test_nothing_issued_leaves_the_driver_idle():
    impl = FakeImpl(flushes=False)
    driver = _driver(impl)
    driver.note_deferred()
    driver.flush(1)
    assert not driver.pending
    driver.wait_layer(10, 1)
    assert _waits(impl) == []


def test_capture_skips_waits(monkeypatch):
    impl = FakeImpl()
    driver = _driver(impl)
    driver.note_deferred()
    driver.flush(1)
    monkeypatch.setattr(lw.torch.cuda, "is_current_stream_capturing", lambda: True)
    driver.wait_layer(13, 1)
    assert _waits(impl) == []


def test_without_a_last_target_layer_events_wait_for_the_next_flush():
    impl = FakeImpl()
    driver = _driver(impl, last=None)
    driver.note_deferred()
    driver.flush(2)
    driver.wait_layer(13, 2)
    assert _waits(impl) == [("layer", 3, 2)]
    assert driver.pending


# ---- Manager arming ---------------------------------------------------------------------------


def _manager(*, can_evict=True, is_draft=False, estimating=False, impl=None):
    manager = object.__new__(kvm.KVCacheManagerV2)
    manager.impl = impl if impl is not None else FakeImpl()
    manager.is_draft = is_draft
    manager.is_estimating_kv_cache = estimating
    manager._can_evict = can_evict
    manager.layer_offsets = {0: 0, 1: 1, 2: 2, 3: 3}
    manager._legacy_draft_layer_ids = {3}
    manager._appended_draft_layer_specs = {}
    manager._on_allocation_stream = set()
    manager._stream = SimpleNamespace(cuda_stream=11)
    return manager


def test_runtime_hook_is_off_by_default():
    assert RuntimeHooks().kv_layerwise_onboard is False


def test_an_unarmed_manager_waits_for_nothing():
    manager = _manager()
    assert manager.layerwise_onboard is None
    manager.wait_layer_onboarded(0)
    assert manager.impl.calls == []


@pytest.mark.parametrize(
    "kwargs", [dict(can_evict=False), dict(is_draft=True), dict(estimating=True)]
)
def test_managers_without_a_host_tier_drafts_and_dry_runs_stay_unarmed(kwargs):
    manager = _manager(**kwargs)
    assert not manager.enable_layerwise_onboard()
    assert manager.layerwise_onboard is None
    assert manager._layer_onboard_wait is None


def test_arming_routes_the_wait_hook_and_retires_at_the_last_target_layer():
    manager = _manager()
    assert manager.enable_layerwise_onboard()
    assert manager.enable_layerwise_onboard(), "arming twice keeps the driver"
    driver = manager.layerwise_onboard
    # Layer 3 is a draft layer: the target forward ends at layer 2.
    assert driver._last_target_layer == 2
    driver.note_deferred()
    driver.flush(4)
    manager.wait_layer_onboarded(1, 4)
    manager.wait_layer_onboarded(2, 4)
    assert _waits(manager.impl) == [("layer", 1, 4), ("layer", 2, 4), ("all", 4)]


def test_the_engine_arms_only_a_model_that_opts_in(monkeypatch):
    calls = []
    monkeypatch.setattr(
        kvm.KVCacheManagerV2, "enable_layerwise_onboard", lambda self: calls.append(self) or True
    )
    manager = _manager()
    _util._arm_kv_layerwise_onboard(manager, SimpleNamespace())
    _util._arm_kv_layerwise_onboard(
        manager, SimpleNamespace(runtime_hooks=RuntimeHooks(kv_layerwise_onboard=False))
    )
    assert calls == []
    _util._arm_kv_layerwise_onboard(
        object(), SimpleNamespace(runtime_hooks=RuntimeHooks(kv_layerwise_onboard=True))
    )
    assert calls == []
    _util._arm_kv_layerwise_onboard(
        manager, SimpleNamespace(runtime_hooks=RuntimeHooks(kv_layerwise_onboard=True))
    )
    assert calls == [manager]


# ---- Context resumes -------------------------------------------------------------------------


class _Cache:
    is_active = False

    def __init__(self):
        self.resumes = []

    def resume(self, stream, **kwargs):
        self.resumes.append((stream, kwargs))
        return True


def _req(request_id=7, disagg=False):
    return SimpleNamespace(py_request_id=request_id, is_disagg_generation_init_state=disagg)


def _armed_manager(monkeypatch, connector_serves=False):
    manager = _manager()
    manager.enable_layerwise_onboard()
    monkeypatch.setattr(
        manager, "_connector_may_serve", lambda req: connector_serves, raising=False
    )
    monkeypatch.setattr(
        manager, "_restore_page_index_bufs", lambda req_id, cache: None, raising=False
    )
    monkeypatch.setattr(
        manager,
        "_resume_context_cache",
        lambda req, cache: manager._resume_and_restore(req.py_request_id, cache),
        raising=False,
    )
    return manager


def test_an_armed_context_resume_defers_its_copies(monkeypatch):
    manager = _armed_manager(monkeypatch)
    cache = _Cache()
    assert manager._resume_context_cache_for_step(_req(), cache)
    assert cache.resumes == [
        (11, dict(optional_reuse_groups=None, optional_reuse_endpoints=None, defer_onboard=True))
    ]
    assert manager.layerwise_onboard.deferred
    assert manager._defer_onboard_request_id is None


@pytest.mark.parametrize("case", ["disagg", "connector", "allocation_stream"])
def test_resumes_whose_pages_a_transfer_writes_do_not_defer(monkeypatch, case):
    manager = _armed_manager(monkeypatch, connector_serves=case == "connector")
    req = _req(disagg=case == "disagg")
    if case == "allocation_stream":
        manager._on_allocation_stream.add(req.py_request_id)
        manager._allocation_stream = SimpleNamespace(cuda_stream=12)
    cache = _Cache()
    assert manager._resume_context_cache_for_step(req, cache)
    assert cache.resumes and all(not kwargs.get("defer_onboard") for _, kwargs in cache.resumes)
    assert not manager.layerwise_onboard.deferred


def test_another_requests_resume_inside_the_window_does_not_defer(monkeypatch):
    manager = _armed_manager(monkeypatch)
    cache = _Cache()
    manager._defer_onboard_request_id = 7
    assert manager._resume_and_restore(8, cache)
    assert cache.resumes == [(11, {})]


def test_prepare_resources_flushes_before_anything_else(monkeypatch):
    manager = _armed_manager(monkeypatch)
    manager.impl.refresh_retention = lambda: manager.impl.calls.append(("refresh",))
    manager.is_draft = True
    manager._prepare_draft_resources = lambda batch: manager.impl.calls.append(("draft",))
    manager.layerwise_onboard.note_deferred()
    manager.prepare_resources(SimpleNamespace(context_requests=[], generation_requests=[]))
    assert [call[0] for call in manager.impl.calls[1:]] == ["refresh", "flush", "draft"]
