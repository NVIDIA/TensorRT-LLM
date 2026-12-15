# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The generation call's ``max_past_kv_length`` during a CUDA graph capture.

A graph bakes the bound at capture, the single-token decode kernel sizes its shared memory from it,
and the dummy requests of a capture are shorter than the longest sequence a replay reaches. During a
capture the bound is therefore the longest length the KV cache holds; outside one it is the host
maximum of the batch.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha, _generation_kv_bound
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def capturing(monkeypatch):
    def set_capturing(value):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: value)

    return set_capturing


def test_eager_call_keeps_the_host_maximum(capturing):
    capturing(False)
    assert _generation_kv_bound(1200, 16407, 1) == 1200


def test_capture_is_bounded_by_the_longest_past_length_before_the_query_tokens(capturing):
    capturing(True)
    assert _generation_kv_bound(16383, 16407, 1) == 16406


def test_capture_leaves_room_for_every_query_token_of_the_call(capturing):
    capturing(True)
    # Four query tokens per row: a regression to ``- 1`` returns 16406.
    assert _generation_kv_bound(16383, 16407, 4) == 16403


def test_capture_keeps_a_longer_host_maximum(capturing):
    capturing(True)
    assert _generation_kv_bound(20000, 16407, 1) == 20000


def test_capture_without_a_known_maximum_keeps_the_host_maximum(capturing):
    capturing(True)
    assert _generation_kv_bound(16383, None, 1) == 16383


def test_capture_is_bounded_by_a_shorter_attention_window(capturing):
    capturing(True)
    assert _generation_kv_bound(1000, 16407, 1, attention_window_size=4096) == 4095
    # A window as long as the cache bounds like a full-attention layer.
    assert _generation_kv_bound(1000, 16407, 1, attention_window_size=16407) == 16406
    assert _generation_kv_bound(1000, 16407, 4, attention_window_size=0) == 16403


def _generation_params(host_len, max_seq_len, tokens_per_row=1, attention_window_size=None):
    """``PhasedFmha.generation_params`` of two generation sequences, the longer one ``host_len``."""
    kv_lens = torch.tensor([host_len, host_len - 5], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_contexts=0,
        num_ctx_tokens=0,
        num_generations=2,
        beam_width=1,
        max_seq_len=max_seq_len,
        kv_lens_runtime=kv_lens,
        kv_lens_cuda_runtime=kv_lens,
        prompt_lens_cuda_runtime=kv_lens,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
    )
    forward_args = SimpleNamespace(
        attention_input_type=AttentionInputType.generation_only,
        enable_dsv4_epilogue_fusion=False,
        is_fused_qkv=False,
        attention_window_size=attention_window_size,
        output=torch.zeros(2, 8),
    )
    owner = SimpleNamespace(_out_tensor=lambda output, *_: output)
    return PhasedFmha.generation_params(
        owner,
        torch.zeros(2, 8),
        None,
        None,
        metadata,
        forward_args,
        torch.zeros(1),
        0,
        2 * tokens_per_row,
        SimpleNamespace(),
    )


def test_generation_params_pass_the_host_maximum_outside_a_capture(capturing):
    capturing(False)
    assert _generation_params(16383, 16407).max_past_kv_length == 16383


def test_generation_params_pass_the_longest_past_length_during_a_capture(capturing):
    capturing(True)
    assert _generation_params(16383, 16407).max_past_kv_length == 16406
    assert _generation_params(16383, 16407, tokens_per_row=4).max_past_kv_length == 16403


def test_generation_params_stay_within_a_shorter_attention_window_during_a_capture(capturing):
    capturing(True)
    params = _generation_params(1000, 16407, attention_window_size=4096)
    assert params.max_past_kv_length == 4095
