# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-launch admission on an attention-DP generation server.

Covers PyExecutor._init_postlaunch_admit gating, the staging of routed
generation-only items in _fetch_new_requests, _run_postlaunch_admission
(build, validation, input-copy wait before gen-init preparation, no collective)
and the shutdown/control flush in _fetch_and_activate_new_requests.
"""

import types
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.mapping import CpType

pytestmark = pytest.mark.cpu_only

GEN = RequestType.REQUEST_TYPE_GENERATION_ONLY
CTX = RequestType.REQUEST_TYPE_CONTEXT_ONLY


def _item(rid, request_type=GEN, prompt_len=8):
    return types.SimpleNamespace(
        id=rid,
        request=types.SimpleNamespace(request_type=request_type, num_input_tokens=prompt_len),
        child_req_ids=None,
    )


class _Built:
    def __init__(self, item):
        self.py_request_id = item.id
        self.prompt_len = item.request.num_input_tokens


class _StrictDist:
    """Records every attribute access other than the plain rank fields."""

    plain = {"rank", "tp_rank", "pp_size", "cp_size", "cp_rank", "cp_config", "tp_size"}

    def __init__(self, rank=0):
        self.__dict__["calls"] = []
        self.__dict__["rank"] = rank
        self.__dict__["tp_rank"] = rank
        self.__dict__["tp_size"] = 8
        self.__dict__["pp_size"] = 1
        self.__dict__["cp_size"] = 1
        self.__dict__["cp_rank"] = 0
        self.__dict__["cp_config"] = {}

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append(name)
            return MagicMock()

        return call


def _executor(*, build=True, genprep=True, in_loop=True, rank=0):
    ex = object.__new__(PyExecutor)
    ex.dist = _StrictDist(rank)
    ex.active_requests = []
    ex.iter_counter = 7
    ex.is_shutdown = False
    ex.control_requests = []
    ex._postlaunch_items = []
    ex._postlaunch_gen_init = []
    ex.enable_iter_perf_stats = False
    ex._pending_num_new_active_requests = 0
    ex._postlaunch_build = build
    ex._postlaunch_genprep = genprep
    ex._postlaunch_in_loop = in_loop
    ex._postlaunch_min_tokens = 0
    ex.should_exclude_last_generation_logits = False
    ex._num_embeddings = None
    # Off, unlike the merge default, so the staged build is seen to pass it on.
    ex.track_unique_tokens = False
    ex._mm_encoder_item_scheduling_enabled = False
    ex._validate_request = Mock()
    ex._handle_errors = Mock()
    ex._fatal_error = None
    ex._disagg_coordinator = Mock()
    ex.kv_cache_transceiver = None
    ex.model_engine = Mock()
    ex.llm_args = types.SimpleNamespace(watermark_config=Mock(), speculative_config=None)
    return ex


# --------------------------------------------------------------------------- gating


def _init_executor(
    *, adp=True, transceiver=True, need_sync=False, benchmark=False, pp=1, opted_in=True
):
    ex = object.__new__(PyExecutor)
    if opted_in:
        ex._postlaunch_admission_opted_in = True
    ex.kv_cache_transceiver = (
        types.SimpleNamespace(_gen_need_sync=need_sync) if transceiver else None
    )
    ex.enable_attention_dp = adp
    ex.is_benchmark_disagg = benchmark
    ex.dist = types.SimpleNamespace(rank=1, pp_size=pp, cp_size=1)
    ex._init_postlaunch_admit()
    return ex


@pytest.mark.parametrize(
    "kwargs, build, genprep",
    [
        pytest.param({}, True, True, id="adp_generation_server"),
        # The class default stands for an executor whose model sets no RuntimeHooks opt-in.
        pytest.param(dict(opted_in=False), False, False, id="not_opted_in"),
        pytest.param(dict(pp=2), False, False, id="pipeline_parallel"),
        # Gen-init preparation needs a rank-local receive poll.
        pytest.param(dict(need_sync=True), True, False, id="need_sync"),
    ],
)
def test_init_gating(kwargs, build, genprep):
    ex = _init_executor(**kwargs)
    assert (ex._postlaunch_build, ex._postlaunch_genprep) == (build, genprep)


# --------------------------------------------------------------------------- post-launch run


def test_postlaunch_builds_then_waits_then_prepares_without_collectives(monkeypatch):
    ex = _executor()
    ex.dist.__dict__["cp_config"] = {"cp_type": CpType.HELIX, "tokens_per_block": 2}
    order = []
    ex.model_engine.wait_for_input_copy = Mock(side_effect=lambda: order.append("wait"))
    ex.disagg.receive_gen_init = Mock(side_effect=lambda reqs: order.append("prep"))
    ex._stage_postlaunch_items([_item(1), _item(2)])
    gen_init = [
        types.SimpleNamespace(
            py_request_id=101,
            prompt_len=5,
            state=LlmRequestState.DISAGG_GENERATION_INIT,
            is_finished=False,
        )
    ]
    ex._postlaunch_gen_init.extend(gen_init)

    def merge_spy(items, **kwargs):
        order.append("build")
        # The engine features that read the whole prompt reach the Helix merge.
        assert kwargs["watermark_config"] is ex.llm_args.watermark_config
        assert kwargs["drafter_reads_prompt"] is False
        return [_Built(i) for i in items]

    monkeypatch.setattr(py_executor_module, "merge_requests", merge_spy)
    ex._run_postlaunch_admission()

    assert order == ["build", "wait", "prep"]
    assert [r.py_request_id for r in ex.active_requests] == [1, 2]
    assert ex._validate_request.call_count == 2
    ex.disagg.receive_gen_init.assert_called_once_with(gen_init)
    assert ex._postlaunch_items == [] and ex._postlaunch_gen_init == []
    assert ex.dist.calls == []


def test_postlaunch_after_a_fatal_error_builds_and_receives_nothing(monkeypatch):
    """After a fatal error the staged items and parked gen-init requests are dropped (the fatal
    drain already failed them): nothing is built, activated or received."""
    ex = _executor()
    ex.disagg.receive_gen_init = Mock()
    ex._stage_postlaunch_items([_item(1)])
    ex._postlaunch_gen_init.append(
        types.SimpleNamespace(
            py_request_id=101,
            prompt_len=5,
            state=LlmRequestState.DISAGG_GENERATION_INIT,
            is_finished=False,
        )
    )
    merge = Mock()
    monkeypatch.setattr(py_executor_module, "merge_requests", merge)
    ex._fatal_error = RuntimeError("fatal")

    ex._run_postlaunch_admission()

    assert ex._postlaunch_items == [] and ex._postlaunch_gen_init == []
    assert ex.active_requests == []
    merge.assert_not_called()
    ex.disagg.receive_gen_init.assert_not_called()
    assert ex.dist.calls == []
