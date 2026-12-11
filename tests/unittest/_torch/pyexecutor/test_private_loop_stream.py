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
"""The executor loop leaves the legacy default stream when the KV connector asks."""

import types

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _executor(wants, connector=True):
    worker = types.SimpleNamespace(wants_private_loop_stream=wants)
    ex = types.SimpleNamespace(
        kv_connector_manager=types.SimpleNamespace(worker=worker) if connector else None,
        _execution_stream_loop_armed=False,
        drafter=None,
        draft_model_engine=None,
        guided_decoder=None,
        is_encoder_decoder=False,
        _mm_encoder_item_scheduling_enabled=False,
    )
    ex._private_loop_stream_scope = lambda: PyExecutor._private_loop_stream_scope(ex)
    return ex


@pytest.mark.parametrize("wants, connector", [(True, True), (False, True), (True, False)])
def test_loop_stream_follows_the_connector_opt_in(wants, connector):
    outer = torch.cuda.current_stream()
    with PyExecutor._overlap_loop_stream_scope(_executor(wants, connector)):
        moved = torch.cuda.current_stream() != outer
    assert moved is (wants and connector)
    assert torch.cuda.current_stream() == outer


def test_private_loop_stream_is_ordered_both_ways_with_the_outer_stream():
    """Work queued before the loop runs first; work queued after it runs last."""
    x = torch.zeros(1 << 20, device="cuda")
    torch.cuda._sleep(50_000_000)
    x.add_(1)
    with PyExecutor._private_loop_stream_scope(_executor(True)):
        x.mul_(3)
        torch.cuda._sleep(50_000_000)
        x.add_(2)
    x.mul_(5)
    torch.cuda.synchronize()
    assert torch.all(x == 25)
