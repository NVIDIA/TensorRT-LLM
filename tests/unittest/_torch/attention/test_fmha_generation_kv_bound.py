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

from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def capturing(monkeypatch):
    def set_capturing(value):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: value)

    return set_capturing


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


@pytest.mark.parametrize(
    "is_capturing,host_len,max_seq_len,tokens_per_row,window,expected",
    [
        (False, 16383, 16407, 1, None, 16383),  # eager: the host maximum
        (True, 16383, 16407, 1, None, 16406),  # capture: the longest past length of the cache
        (True, 16383, 16407, 4, None, 16403),  # room for every query token ("- 1" gives 16406)
        (True, 20000, 16407, 1, None, 20000),  # a longer host maximum is kept
        (True, 16383, None, 1, None, 16383),  # no known maximum: the host maximum
        (True, 1000, 16407, 1, 4096, 4095),  # a shorter attention window bounds it
        (True, 1000, 16407, 1, 16407, 16406),  # a window as long as the cache: full attention
        (True, 1000, 16407, 4, 0, 16403),  # no window
    ],
)
def test_generation_params_max_past_kv_length(
    capturing, is_capturing, host_len, max_seq_len, tokens_per_row, window, expected
):
    capturing(is_capturing)
    params = _generation_params(host_len, max_seq_len, tokens_per_row, window)
    assert params.max_past_kv_length == expected
