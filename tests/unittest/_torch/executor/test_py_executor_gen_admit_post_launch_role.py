# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-launch generation admission runs only on disagg generation servers.

On a context-only server the post-launch pass has no generation-init work to
overlap: it only moves the request fetch after the launch, and a request that
arrives during a step wait then waits one more prefill step (TTFT). The pass is
therefore armed at init (``_gen_admit_post_launch_supported()``) and turned on
by the first generation-only request the executor fetches, unless the server
is declared ``llm_args.context_only``.

The executor is partially built (``object.__new__``); the methods under test run
as written.
"""

import types

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only


def _executor(monkeypatch, *, context_only=False, attention_dp=False, pp_size=1, transceiver=True):
    monkeypatch.setattr(py_executor_module, "is_gen_only_no_context_benchmark", lambda: False)
    ex = object.__new__(PyExecutor)
    ex.kv_cache_transceiver = object() if transceiver else None
    ex.disable_overlap_scheduler = False
    ex.enable_attention_dp = attention_dp
    ex.dist = types.SimpleNamespace(pp_size=pp_size, rank=0)
    ex._is_kv_manager_v2 = True
    ex.kv_cache_manager = types.SimpleNamespace(prepare_disagg_gen_init=lambda req: True)
    ex.llm_args = types.SimpleNamespace(context_only=context_only)
    return ex


def _request(generation_only):
    return types.SimpleNamespace(is_generation_only_request=generation_only)


def test_supported_structural_terms(monkeypatch):
    assert _executor(monkeypatch)._gen_admit_post_launch_supported()
    assert not _executor(monkeypatch, context_only=True)._gen_admit_post_launch_supported()
    assert not _executor(monkeypatch, attention_dp=True)._gen_admit_post_launch_supported()
    assert not _executor(monkeypatch, pp_size=4)._gen_admit_post_launch_supported()
    assert not _executor(monkeypatch, transceiver=False)._gen_admit_post_launch_supported()


def test_default_is_armed_not_on(monkeypatch):
    ex = _executor(monkeypatch)
    ex._init_gen_admit_post_launch()
    assert ex._gen_admit_post_launch is False
    assert ex._gen_admit_post_launch_armed is True


def test_unsupported_server_is_neither_on_nor_armed(monkeypatch):
    ex = _executor(monkeypatch, attention_dp=True)
    assert ex._init_gen_admit_post_launch() is False
    assert not ex._gen_admit_post_launch and not ex._gen_admit_post_launch_armed


def _fetching_executor(monkeypatch, batches):
    """An armed executor whose _fetch_and_activate_new_requests runs as written."""
    ex = _executor(monkeypatch)
    ex._init_gen_admit_post_launch()
    ex.active_requests = []
    ex.waiting_queue = []
    ex.iter_counter = 0
    ex.kv_connector_manager = None
    ex._kv_hooks = None
    ex._mm_encoder_item_scheduling_enabled = False
    ex._validate_request = lambda request: None
    pending = list(batches)
    ex._fetch_new_requests = lambda waiting_queue, active_requests: pending.pop(0)
    return ex


def test_context_only_traffic_never_turns_it_on(monkeypatch):
    ex = _fetching_executor(monkeypatch, [[_request(False)] for _ in range(5)] + [[]])
    for _ in range(6):
        ex._fetch_and_activate_new_requests()
    assert ex._gen_admit_post_launch is False
    assert ex._gen_admit_post_launch_armed is True
    assert len(ex.active_requests) == 5


def test_first_generation_only_request_turns_it_on_for_good(monkeypatch):
    ex = _fetching_executor(
        monkeypatch, [[_request(False)], [_request(False), _request(True)], [_request(False)]]
    )
    ex._fetch_and_activate_new_requests()
    assert ex._gen_admit_post_launch is False
    got = ex._fetch_and_activate_new_requests()
    assert len(got) == 2 and len(ex.active_requests) == 3
    assert ex._gen_admit_post_launch is True and ex._gen_admit_post_launch_armed is False
    ex._fetch_and_activate_new_requests()
    assert ex._gen_admit_post_launch is True


def test_truthy_non_bool_attribute_does_not_count(monkeypatch):
    # A method bound where the property belongs is truthy; only a real True counts.
    ex = _fetching_executor(
        monkeypatch, [[types.SimpleNamespace(is_generation_only_request=lambda: 0)]]
    )
    ex._fetch_and_activate_new_requests()
    assert ex._gen_admit_post_launch is False


def test_off_server_is_never_armed(monkeypatch):
    ex = _executor(monkeypatch, context_only=True)
    assert ex._init_gen_admit_post_launch() is False
    ex.active_requests = []
    ex.waiting_queue = []
    ex.iter_counter = 0
    ex.kv_connector_manager = None
    ex._kv_hooks = None
    ex._mm_encoder_item_scheduling_enabled = False
    ex._validate_request = lambda request: None
    ex._fetch_new_requests = lambda waiting_queue, active_requests: [_request(True)]
    ex._fetch_and_activate_new_requests()
    assert ex._gen_admit_post_launch is False
