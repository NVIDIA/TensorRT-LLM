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
and the draft loop of a one-model drafter appends tokens beyond the dummy requests of a capture.
During the capture of such a drafter the bound is therefore the longest length the KV cache holds.
In every other case it is the host maximum of the batch.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.phased import (
    PhasedFmha,
    bound_capture_by_max_seq_len,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def capturing(monkeypatch):
    def set_capturing(value):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: value)

    return set_capturing


class _MetadataWithoutMaxSeqLen(SimpleNamespace):
    """Metadata whose ``max_seq_len`` is not set, as in a CPU-only test."""

    @property
    def max_seq_len(self):
        raise AssertionError("max_seq_len should be set for no kv cache attention")


def _generation_params(host_len, max_seq_len, tokens_per_row=1, attention_window_size=None):
    """``PhasedFmha.generation_params`` of two generation sequences, the longer one ``host_len``."""
    kv_lens = torch.tensor([host_len, host_len - 5], dtype=torch.int32)
    fields = dict(
        num_contexts=0,
        num_ctx_tokens=0,
        num_generations=2,
        beam_width=1,
        kv_lens_runtime=kv_lens,
        kv_lens_cuda_runtime=kv_lens,
        prompt_lens_cuda_runtime=kv_lens,
        is_spec_decoding_enabled=False,
        use_spec_decoding=False,
    )
    if max_seq_len == "unset":
        metadata = _MetadataWithoutMaxSeqLen(**fields)
    else:
        metadata = SimpleNamespace(max_seq_len=max_seq_len, **fields)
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
    "is_capturing,bounded,host_len,max_seq_len,tokens_per_row,window,expected",
    [
        (False, True, 16383, 16407, 1, None, 16383),  # eager: the host maximum
        (True, True, 16383, 16407, 1, None, 16406),  # drafter capture: the longest past length
        (
            True,
            True,
            16383,
            16407,
            4,
            None,
            16403,
        ),  # room for every query token ("- 1" gives 16406)
        (True, True, 20000, 16407, 1, None, 20000),  # a longer host maximum is kept
        (True, True, 16383, None, 1, None, 16383),  # no known maximum: the host maximum
        (True, True, 1000, 16407, 1, 4096, 4095),  # a shorter attention window bounds it
        (True, True, 1000, 16407, 1, 16407, 16406),  # a window as long as the cache: full attention
        (True, True, 1000, 16407, 4, 0, 16403),  # no window
        (True, False, 354, 16384, 1, 16384, 354),  # any other capture: the host maximum
        (True, False, 354, 16384, 4, None, 354),  # any other capture: the host maximum
    ],
)
def test_generation_params_max_past_kv_length(
    capturing, is_capturing, bounded, host_len, max_seq_len, tokens_per_row, window, expected
):
    capturing(is_capturing)
    with bound_capture_by_max_seq_len() if bounded else contextlib.nullcontext():
        params = _generation_params(host_len, max_seq_len, tokens_per_row, window)
    assert params.max_past_kv_length == expected


@pytest.mark.parametrize("is_capturing", [False, True])
def test_generation_params_do_not_read_max_seq_len_outside_the_bounded_capture(
    capturing, is_capturing
):
    capturing(is_capturing)
    params = _generation_params(354, "unset")
    assert params.max_past_kv_length == 354


def test_bounded_capture_ends_with_its_context(capturing):
    capturing(True)
    with bound_capture_by_max_seq_len():
        assert _generation_params(354, 16384).max_past_kv_length == 16383
    assert _generation_params(354, 16384).max_past_kv_length == 354


@pytest.mark.parametrize(
    "host_len,max_seq_len,cap,tokens_per_row,window,expected",
    [
        (1024, 131072, 2054, 1, None, 2053),  # short-family cap bounds full cache max_seq_len
        (1024, 131072, 2054, 4, None, 2050),  # subtracts query width for multi-token verify/step-0
        (1024, 1024, 2054, 1, None, 1024),  # cap never exceeds cache max_seq_len or host_len
        (500, 1000, 2054, 1, None, 999),  # smaller max_seq_len wins over larger cap
        (500, 131072, 2054, 1, 1024, 1023),  # shorter attention window still wins over cap
        (500, 131072, 2054, 1, 4096, 2053),  # shorter cap wins over larger attention window
        (2100, 131072, 2054, 1, None, 2100),  # longer host maximum is kept
    ],
)
def test_bounded_capture_with_seq_len_cap(
    capturing, host_len, max_seq_len, cap, tokens_per_row, window, expected
):
    capturing(True)
    with bound_capture_by_max_seq_len(cap):
        params = _generation_params(host_len, max_seq_len, tokens_per_row, window)
    assert params.max_past_kv_length == expected
    # Cap does not leak to an uncapped capture after the context exits.
    with bound_capture_by_max_seq_len():
        assert _generation_params(500, 16384).max_past_kv_length == 16383
