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
"""Parsing of TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH (MLA chunked prefill buffer batch size)."""

import pytest

from tensorrt_llm._torch.attention_backend.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.pyexecutor.py_executor_creator import _mla_chunked_prefill_buffer_batch

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_or_blank_keeps_the_default_of_four(value):
    assert _mla_chunked_prefill_buffer_batch(value) is None
    assert AttentionRuntimeFeatures().chunked_prefill_buffer_batch_size == 4


@pytest.mark.parametrize(
    "value, expected", [("16", 16), (" 16 ", 16), ("1", 1), ("4", 4), ("+8", 8)]
)
def test_integer_value_is_used(value, expected):
    assert _mla_chunked_prefill_buffer_batch(value) == expected


@pytest.mark.parametrize("value", ["0", "-3"])
def test_value_below_one_becomes_one(value):
    assert _mla_chunked_prefill_buffer_batch(value) == 1


@pytest.mark.parametrize("value", ["abc", "16.0", "1e2", "0x10", "16k", "sixteen"])
def test_non_integer_value_raises_a_named_error(value):
    with pytest.raises(
        ValueError, match="TRTLLM_MLA_CHUNKED_PREFILL_BUFFER_BATCH must be an integer"
    ):
        _mla_chunked_prefill_buffer_batch(value)
