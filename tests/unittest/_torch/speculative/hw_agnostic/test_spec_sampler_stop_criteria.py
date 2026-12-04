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
"""SpecSampler.update_requests stops real requests exactly as add_token + handle_stop_criteria."""

import random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import add_token
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import handle_stop_criteria
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    SampleStateSpec,
    SampleStateTensorsSpec,
    SpecSampler,
)
from tensorrt_llm.bindings.executor import FinishReason

pytestmark = pytest.mark.cpu_only

DRAFT_LEN = 3
MAX_SEQ_LEN = 64
# A small vocabulary, so end ids and stop words come up often.
VOCAB = 10
END_ID = 5
END_IDS = (END_ID, END_ID, None, -1)
STOP_WORDS = (
    None,
    [],
    [[7]],
    [[3, 4]],
    [[9], [2, 8, 2]],
    [[1, 2, 3, 4, 5, 6]],
)
NUM_REQUESTS = 32
NUM_STEPS = 10
# Requests 0 and 1 run through every step: no end id, no stop words, and at most
# NUM_STEPS * (DRAFT_LEN + 1) new tokens after a 1-token prompt stay below MAX_SEQ_LEN.
NUM_LONG_RUNNERS = 2


def _request(request_id, rng):
    if request_id < NUM_LONG_RUNNERS:
        prompt_len, max_new_tokens, end_id, stop_words = 1, 1000, None, None
    else:
        prompt_len = rng.choice((1, 8, 40, 60, 63, MAX_SEQ_LEN))
        max_new_tokens = rng.randint(1, 30)
        end_id = rng.choice(END_IDS)
        stop_words = rng.choice(STOP_WORDS)
    request = LlmRequest(
        request_id=request_id,
        seq_slot=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=[rng.randrange(VOCAB) for _ in range(prompt_len)],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=end_id,
        stop_words_list=stop_words,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    return request


def _reference_update(requests, new_tokens, new_tokens_lens):
    """The accepted-token loop as add_token + handle_stop_criteria."""
    for request in requests:
        if request.state == LlmRequestState.GENERATION_COMPLETE:
            continue
        for step in range(new_tokens_lens[request.py_seq_slot]):
            new_token = add_token(request, new_tokens, beam_idx=0, step=step)
            if handle_stop_criteria(request, new_token, max_seq_len=MAX_SEQ_LEN, beam_idx=0):
                break


def _state(requests, new_tokens, new_tokens_lens):
    host = SampleStateTensorsSpec(
        new_tokens=torch.tensor(new_tokens, dtype=torch.int32),
        new_tokens_lens=torch.tensor(new_tokens_lens, dtype=torch.int32),
        next_draft_tokens=torch.zeros(NUM_REQUESTS, DRAFT_LEN, dtype=torch.int32),
    )
    return SampleStateSpec(
        requests=requests,
        device=host,
        host=host,
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=DRAFT_LEN,
        draft_lens=[DRAFT_LEN] * len(requests),
    )


@pytest.mark.parametrize("seed", [0])
def test_update_requests_matches_handle_stop_criteria(monkeypatch, seed):
    reasons = {}
    finish_by = LlmRequest.finish_by

    def recording_finish_by(request, reason, beam):
        reasons.setdefault(id(request), []).append((reason, beam))
        finish_by(request, reason, beam)

    monkeypatch.setattr(LlmRequest, "finish_by", recording_finish_by)
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = MAX_SEQ_LEN
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = DRAFT_LEN + 1

    # Two copies of one workload: update_requests drives one, the reference the other.
    actual = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    expected = [_request(i, random.Random(seed * 1000 + i)) for i in range(NUM_REQUESTS)]
    rng = random.Random(seed)
    # Requests that completed before this batch are skipped.
    for index in rng.sample(range(NUM_LONG_RUNNERS, NUM_REQUESTS), 3):
        actual[index].state = expected[index].state = LlmRequestState.GENERATION_COMPLETE

    for step in range(NUM_STEPS):
        # new_tokens: [DRAFT_LEN + 1, slots, beam]
        new_tokens = [
            [[rng.randrange(VOCAB)] for _ in range(NUM_REQUESTS)] for _ in range(DRAFT_LEN + 1)
        ]
        new_tokens_lens = [rng.randint(1, DRAFT_LEN + 1) for _ in range(NUM_REQUESTS)]
        sampler.update_requests(_state(actual, new_tokens, new_tokens_lens))
        _reference_update(expected, new_tokens, new_tokens_lens)
        for got, want in zip(actual, expected):
            label = f"seed {seed} step {step} request {got.py_request_id}"
            assert got.get_tokens(0) == want.get_tokens(0), label
            assert got.state == want.state, label
            assert reasons.get(id(got)) == reasons.get(id(want)), label

    # The workload reaches every finish reason; the long runners are still running.
    finished = [reasons[id(r)][0][0] for r in expected if id(r) in reasons]
    assert {FinishReason.END_ID, FinishReason.LENGTH, FinishReason.STOP_WORDS} <= set(finished)
    for runner in actual[:NUM_LONG_RUNNERS]:
        assert runner.state == LlmRequestState.GENERATION_IN_PROGRESS
        assert len(runner.get_tokens(0)) >= 1 + NUM_STEPS


def test_spec_host_native_fallback_for_setattr_and_slots():
    """Non-plain request types (__setattr__, __getattr__, __slots__, MRO property) decline cleanly."""
    from tensorrt_llm._torch.speculative import spec_host

    assert spec_host.available(), "bindings.internal.spec_host must be compiled into main bindings"
    assert spec_host.type_check(LlmRequest) == (True, "")

    writes: list[str] = []

    class CustomSetAttrRequest(LlmRequest):
        def __setattr__(self, name, value):
            writes.append(name)
            super().__setattr__(name, value)

    class CustomGetAttrRequest(LlmRequest):
        def __getattr__(self, name):
            raise AttributeError(name)

    class SlottedOnlyRequest:
        __slots__ = ("py_seq_slot",)

    class SlottedFieldRequest(LlmRequest):
        __slots__ = ("py_seq_slot",)

    class PropertyFieldRequest(LlmRequest):
        @property
        def py_rewind_len(self):
            return self._rewind

        @py_rewind_len.setter
        def py_rewind_len(self, value):
            self._rewind = value

    for cls, expected_substr in (
        (CustomSetAttrRequest, "__setattr__"),
        (CustomGetAttrRequest, "__getattr__"),
        (SlottedOnlyRequest, "__dict__"),
        (SlottedFieldRequest, "MRO"),
        (PropertyFieldRequest, "MRO"),
    ):
        plain, reason = spec_host.type_check(cls)
        assert plain is False
        assert expected_substr in reason

    # Verify SpecSampler.update_requests declines native fused_update and falls back to Python
    # without skipping the custom __setattr__ hook.
    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = MAX_SEQ_LEN
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = DRAFT_LEN + 1

    req = CustomSetAttrRequest(
        request_id=0,
        seq_slot=0,
        max_new_tokens=16,
        input_tokens=[1, 2],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=END_ID,
    )
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    writes.clear()

    before_declines = spec_host.counters()["declines"]
    new_tokens = [[[3]], [[END_ID]], [[4]], [[6]]]
    new_tokens_lens = [2]
    state = SampleStateSpec(
        requests=[req],
        device=None,
        host=SampleStateTensorsSpec(
            new_tokens=torch.tensor(new_tokens, dtype=torch.int32),
            new_tokens_lens=torch.tensor(new_tokens_lens, dtype=torch.int32),
            next_draft_tokens=torch.tensor([[7, 8, 9]], dtype=torch.int32),
        ),
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=DRAFT_LEN,
        draft_lens=[DRAFT_LEN],
    )
    sampler.update_requests(state)
    assert spec_host.counters()["declines"] == before_declines + 1
    assert req.get_tokens(0) == [1, 2, 3, END_ID]
    assert req.state == LlmRequestState.GENERATION_COMPLETE
    assert "py_draft_tokens" in writes
    assert "py_decoding_iter" in writes


def test_spec_host_scan_and_pack_parity():
    """Verify scan_sample, scan_sample2, pack_slots, and pack_int32 bounds and exact parity."""
    from tensorrt_llm._torch.speculative import spec_host

    assert spec_host.available()
    rng = random.Random(42)
    reqs = [_request(i, rng) for i in range(6)]
    reqs[0].py_draft_tokens = [1, 2, 3]
    reqs[0].py_draft_tokens_effective_len = 2
    reqs[1].py_draft_tokens = [4, 5]
    reqs[1].py_draft_tokens_effective_len = None
    reqs[2].py_draft_tokens = []
    reqs[2].py_verify_len = 3

    s1 = spec_host.scan_sample(reqs)
    s2 = spec_host.scan_sample2(reqs, None, 0)
    assert s1 == s2
    assert s1[0][:3] == [2, 2, 0]
    assert s1[1] == tuple(r.py_seq_slot for r in reqs)
    assert s1[2] is True

    # Matching staged slot list omits the slot tuple.
    s2_matched = spec_host.scan_sample2(reqs, reqs, len(reqs))
    assert s2_matched[0] == s1[0]
    assert s2_matched[1] is None
    assert s2_matched[2:] == s1[2:]

    # pack_slots writes int64 sequence slots and returns -1 on non-int slot.
    slots_buf = torch.empty(len(reqs), dtype=torch.int64)
    assert spec_host.pack_slots(reqs, len(reqs), slots_buf.data_ptr()) == len(reqs)
    assert slots_buf.tolist() == [r.py_seq_slot for r in reqs]
    reqs[0].py_seq_slot = None
    assert spec_host.pack_slots(reqs, len(reqs), slots_buf.data_ptr()) == -1

    # pack_int32 check-only and write paths plus rejection of bad values.
    lists = ([1, -2, 3], [2**31 - 1, -(2**31)])
    assert spec_host.pack_int32(lists, 0, 5) == 5
    out = torch.empty(5, dtype=torch.int32)
    assert spec_host.pack_int32(lists, out.data_ptr(), 5) == 5
    assert out.tolist() == [1, -2, 3, 2**31 - 1, -(2**31)]
    assert spec_host.pack_int32(([2**31],), 0, 1) == -1
    assert spec_host.pack_int32(([True],), 0, 1) == -1
    assert spec_host.pack_int32(([1, 2],), 0, 3) == -1


def test_r0_nogil_spec_stats_and_in_prog_filter():
    """Verify fast_accumulate_spec_stats and fast_filter_in_prog_responses parity."""
    from tensorrt_llm.bindings.internal import r0_nogil

    reqs = [
        SimpleNamespace(
            py_num_draft_tokens_verified=4,
            py_num_accepted_draft_tokens=2,
            py_total_draft_tokens=1,
            py_total_accepted_draft_tokens=1,
            py_per_pos_drafted=[0, 0],
            py_per_pos_accepted=[0],
        ),
        SimpleNamespace(
            py_num_draft_tokens_verified=0,
            py_num_accepted_draft_tokens=0,
            py_total_draft_tokens=5,
            py_total_accepted_draft_tokens=3,
            py_per_pos_drafted=[5],
            py_per_pos_accepted=[3],
        ),
    ]
    r0_nogil.fast_accumulate_spec_stats(reqs, 3)
    assert reqs[0].py_num_draft_tokens_verified == 0
    assert reqs[0].py_total_draft_tokens == 4  # 1 + min(4, 3)
    assert reqs[0].py_total_accepted_draft_tokens == 3
    assert reqs[0].py_per_pos_drafted == [1, 1, 1, 1]
    assert reqs[0].py_per_pos_accepted == [1, 1]
    assert reqs[1].py_total_draft_tokens == 5

    gen_in_prog = LlmRequestState.GENERATION_IN_PROGRESS.value
    steady_stream = SimpleNamespace(
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        state_value=gen_in_prog,
        return_perf_metrics=False,
        streaming=True,
        is_generation_only_request=True,
        py_gen_first_emitted=True,
        py_decoding_iter=3,
    )
    emit_stream = SimpleNamespace(
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        state_value=gen_in_prog,
        return_perf_metrics=False,
        streaming=True,
        is_generation_only_request=True,
        py_gen_first_emitted=True,
        py_decoding_iter=4,
    )
    first_iter_nonstream = SimpleNamespace(
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        state_value=gen_in_prog,
        return_perf_metrics=False,
        streaming=False,
        is_generation_only_request=False,
        py_gen_first_emitted=False,
        py_decoding_iter=1,
    )
    steady_nonstream = SimpleNamespace(
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        state_value=gen_in_prog,
        return_perf_metrics=False,
        streaming=False,
        is_generation_only_request=False,
        py_gen_first_emitted=False,
        py_decoding_iter=2,
    )
    fast, slow = r0_nogil.fast_filter_in_prog_responses(
        [steady_stream, emit_stream, first_iter_nonstream, steady_nonstream],
        gen_in_prog,
        4,
        1,
    )
    assert fast == [steady_stream, steady_nonstream]
    assert slow == [emit_stream, first_iter_nonstream]


def test_spec_host_int_subclass_end_id_and_sampler_only_scan():
    """Verify int-subclass py_end_id uses Python equality and check_outputs=False skips output attrs."""
    from tensorrt_llm._torch.speculative import spec_host

    assert spec_host.available()

    class AliasEndId(int):
        def __eq__(self, other):
            return other == 7

    req = LlmRequest(
        request_id=0,
        seq_slot=0,
        max_new_tokens=16,
        input_tokens=[1, 2],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=END_ID,
    )
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    req.py_end_id = AliasEndId(5)

    sampler = SpecSampler.__new__(SpecSampler)
    sampler.max_seq_len = MAX_SEQ_LEN
    sampler.draft_len = DRAFT_LEN
    sampler.max_accepted_path_len = DRAFT_LEN + 1

    before_calls = spec_host.counters()["native_calls"]
    state = SampleStateSpec(
        requests=[req],
        device=None,
        host=SampleStateTensorsSpec(
            new_tokens=torch.tensor([[[3]], [[7]], [[5]], [[9]]], dtype=torch.int32),
            new_tokens_lens=torch.tensor([4], dtype=torch.int32),
            next_draft_tokens=torch.tensor([[10, 11, 12]], dtype=torch.int32),
        ),
        sampler_event=SimpleNamespace(synchronize=lambda: None),
        runtime_draft_len=DRAFT_LEN,
        draft_lens=[DRAFT_LEN],
    )
    sampler.update_requests(state)
    # Native path must run and stop at token 7 (matching AliasEndId.__eq__), not token 5.
    assert spec_host.counters()["native_calls"] > before_calls
    assert req.get_tokens(0) == [1, 2, 3, 7]
    assert req.state == LlmRequestState.GENERATION_COMPLETE

    # check_outputs=False must never touch py_additional_outputs or logits properties.
    class GuardedOutputRequest(LlmRequest):
        @property
        def py_additional_outputs(self):
            raise RuntimeError("sampler scan must not touch py_additional_outputs")

        @py_additional_outputs.setter
        def py_additional_outputs(self, _value):
            pass

    g_req = GuardedOutputRequest(
        request_id=1,
        seq_slot=3,
        max_new_tokens=8,
        input_tokens=[1, 2],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        is_streaming=False,
        end_id=END_ID,
    )
    g_req.py_draft_tokens = [4, 5]
    lens, slots, any_verify, any_logits, any_add = spec_host.scan_sample2(
        [g_req], None, 0, check_verify_len=False, check_outputs=False
    )
    assert lens == [2]
    assert slots == (3,)
    assert (any_verify, any_logits, any_add) == (False, False, False)
