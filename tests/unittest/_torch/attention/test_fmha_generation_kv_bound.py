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

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.phased import _generation_kv_bound

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def capturing(monkeypatch):
    def set_capturing(value):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: value)

    return set_capturing


def test_eager_call_keeps_the_host_maximum(capturing):
    capturing(False)
    assert _generation_kv_bound(1200, 16407) == 1200


def test_capture_is_bounded_by_the_longest_length_the_cache_holds(capturing):
    capturing(True)
    assert _generation_kv_bound(16383, 16407) == 16407


def test_capture_keeps_a_longer_host_maximum(capturing):
    capturing(True)
    assert _generation_kv_bound(20000, 16407) == 20000


def test_capture_without_a_known_maximum_keeps_the_host_maximum(capturing):
    capturing(True)
    assert _generation_kv_bound(16383, None) == 16383
