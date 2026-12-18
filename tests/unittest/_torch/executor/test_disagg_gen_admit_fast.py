# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_DISAGG_GEN_ADMIT_FAST: the int32-array merge of a generation-only request.

With the knob on, ``executor_request_to_llm_request`` hands a generation-only
request's prompt to the ``LlmRequest`` constructor as the executor request's
int32 array instead of a Python list. The request it builds must be
the same: tokens, lengths, type, state, context phase params, and the sequence
slot / KV bookkeeping the scheduler derives from them.
"""

import numpy as np
import pytest

import tensorrt_llm._torch.pyexecutor.llm_request as llm_request_module
from tensorrt_llm._torch.pyexecutor.llm_request import executor_request_to_llm_request
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager
from tensorrt_llm.bindings import executor as trtllm

pytestmark = pytest.mark.skipif(
    not hasattr(trtllm.Request, "input_token_ids_array"),
    reason="bindings without Request.input_token_ids_array",
)


def _executor_request(request_id, tokens, request_type):
    context_phase_params = (
        trtllm.ContextPhaseParams([100], request_id, None, None, None, None)
        if request_type == trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
        else None
    )
    return trtllm.Request(
        input_token_ids=list(tokens),
        max_tokens=64,
        type=request_type,
        context_phase_params=context_phase_params,
    )


def _merge(monkeypatch, fast, request_id, executor_request):
    monkeypatch.setattr(llm_request_module, "_DISAGG_GEN_ADMIT_FAST", fast)
    return executor_request_to_llm_request(
        request_id, executor_request, child_req_ids=[], exclude_last_generation_logits=False
    )


def _signature(req):
    cpp = req.context_phase_params
    return (
        list(req.get_tokens(0)),
        req.prompt_len,
        req.py_orig_prompt_len,
        req.get_num_tokens(0),
        req.max_new_tokens,
        req.llm_request_type,
        req.state,
        req.py_request_id,
        None if cpp is None else (list(cpp.first_gen_tokens), cpp.req_id),
    )


def test_array_is_an_owned_int32_copy():
    tokens = [(i * 7919) % 200003 for i in range(4099)]
    er = _executor_request(1, tokens, trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY)
    arr = er.input_token_ids_array
    assert arr.dtype == np.int32 and arr.ndim == 1 and arr.flags["C_CONTIGUOUS"]
    del er
    assert arr.tolist() == tokens


@pytest.mark.parametrize("num_tokens", [1, 33, 32768, 167000])
def test_knob_on_builds_the_same_generation_only_request(monkeypatch, num_tokens):
    tokens = [(i * 7919 + 11) % 202048 for i in range(num_tokens)]
    gen = trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
    off = _merge(monkeypatch, False, 7, _executor_request(7, tokens, gen))
    on = _merge(monkeypatch, True, 7, _executor_request(7, tokens, gen))
    assert _signature(on) == _signature(off)
    assert list(on.get_tokens(0)) == tokens


def test_knob_on_leaves_other_request_types_on_the_list_path(monkeypatch):
    tokens = list(range(100, 164))
    er = _executor_request(9, tokens, trtllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)
    calls = []
    real = trtllm.Request.input_token_ids_array

    def spy(self):
        calls.append(1)
        return real.fget(self)

    monkeypatch.setattr(trtllm.Request, "input_token_ids_array", property(spy), raising=True)
    req = _merge(monkeypatch, True, 9, er)
    assert calls == [] and list(req.get_tokens(0)) == tokens


def test_seq_slots_match(monkeypatch):
    gen = trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
    slots = {}
    for fast in (False, True):
        mgr = SeqSlotManager(8)
        reqs = [
            _merge(
                monkeypatch, fast, rid, _executor_request(rid, range(rid * 10, rid * 10 + 257), gen)
            )
            for rid in (3, 4, 5)
        ]
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = reqs
        mgr.prepare_resources(batch)
        slots[fast] = [(r.py_request_id, r.py_seq_slot, list(r.get_tokens(0))) for r in reqs]
    assert slots[True] == slots[False]


def test_ctor_accepts_array_and_list_alike():
    tokens = [5, 6, 7, 2**31 - 1, 0]
    er = _executor_request(11, tokens, trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY)
    from_array = executor_request_to_llm_request(
        11,
        er,
        child_req_ids=[],
        exclude_last_generation_logits=False,
        input_token_ids=er.input_token_ids_array,
    )
    from_list = executor_request_to_llm_request(
        11, er, child_req_ids=[], exclude_last_generation_logits=False, input_token_ids=list(tokens)
    )
    assert list(from_array.get_tokens(0)) == list(from_list.get_tokens(0)) == tokens
