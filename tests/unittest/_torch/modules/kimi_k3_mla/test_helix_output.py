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
"""KimiK3MLAAttention under Helix: the combine's result reaches the output gate without a copy, and the output
projection takes the BF16 (or FP8) push GEMM unless the output is reduce-scattered (attention DP)."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.mla import MLA
from tensorrt_llm._torch.modules.kimi_k3_mla import kimi_k3_mla_attention as k3_mla
from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention


def _armed(armed=True):
    return SimpleNamespace(_helix_combined_armed=armed, _helix_combined_pending=None)


def test_combined_output_reaches_the_gate_without_a_copy():
    attn = _armed()
    output = torch.zeros(4, 8)
    combined = torch.randn(4, 8)
    assert KimiK3MLAAttention._helix_combined_output_override(attn, combined, output)
    # A second result of the same forward is copied by the caller.
    assert not KimiK3MLAAttention._helix_combined_output_override(attn, combined, output)
    got = k3_mla._take_helix_combined(attn, output)
    assert got.data_ptr() == combined.data_ptr() and got.shape == output.shape
    assert not output.any()
    assert attn._helix_combined_pending is None
    assert k3_mla._take_helix_combined(attn, output) is output


def test_combined_output_is_copied_when_it_is_part_of_the_buffer():
    attn = _armed()
    buffer = torch.zeros(6, 8)
    combined = torch.randn(4, 8)
    assert KimiK3MLAAttention._helix_combined_output_override(attn, combined, buffer[:4])
    got = k3_mla._take_helix_combined(attn, buffer)
    assert got is buffer
    assert torch.equal(buffer[:4], combined) and not buffer[4:].any()


def test_combined_output_is_kept_only_inside_forward():
    attn = _armed(armed=False)
    assert not KimiK3MLAAttention._helix_combined_output_override(
        attn, torch.zeros(2, 8), torch.zeros(2, 8)
    )
    assert attn._helix_combined_pending is None


def _projecting(monkeypatch, *, helix, attention_dp):
    """A module with the attributes ``_project_output_impl`` reads, and the calls it makes."""
    attn = KimiK3MLAAttention.__new__(KimiK3MLAAttention)
    torch.nn.Module.__init__(attn)
    attn.mapping = SimpleNamespace(has_cp_helix=lambda: helix, enable_attention_dp=attention_dp)
    attn.o_proj = SimpleNamespace(weight=torch.zeros(16, 8))
    attn.bf16_ar_push = SimpleNamespace(output=torch.zeros(4, 16))
    calls = []

    def push(x, weight, target):
        calls.append("push")
        return True

    def base(self, attn_output, position_ids, attn_metadata, all_reduce_params):
        calls.append("base")
        return attn_output

    monkeypatch.setattr(k3_mla, "push_bf16_projection", push)
    monkeypatch.setattr(MLA, "_project_output_impl", base)
    return attn, calls


@pytest.mark.parametrize(
    "helix,attention_dp,expected",
    [(False, False, "push"), (True, False, "push"), (True, True, "base"), (False, True, "push")],
)
def test_output_projection_pushes_under_helix_without_attention_dp(
    monkeypatch, helix, attention_dp, expected
):
    attn, calls = _projecting(monkeypatch, helix=helix, attention_dp=attention_dp)
    x = torch.zeros(4, 8)
    out = KimiK3MLAAttention._project_output_impl(attn, x, None, None, None)
    assert calls == [expected]
    assert out is (attn.bf16_ar_push.output if expected == "push" else x)


def test_output_projection_takes_the_fp8_push_where_the_bf16_one_does_not_apply(monkeypatch):
    attn, calls = _projecting(monkeypatch, helix=True, attention_dp=False)
    monkeypatch.setattr(k3_mla, "push_bf16_projection", lambda x, weight, target: False)
    pushes = [True, False]

    def push_fp8(x, linear, target):
        assert linear is attn.o_proj and target is attn.bf16_ar_push
        calls.append("fp8")
        return pushes.pop(0)

    monkeypatch.setattr(k3_mla, "push_fp8_projection", push_fp8)
    x = torch.zeros(4, 8)
    assert (
        KimiK3MLAAttention._project_output_impl(attn, x, None, None, None)
        is attn.bf16_ar_push.output
    )
    # Neither push applies: the base projection runs.
    assert KimiK3MLAAttention._project_output_impl(attn, x, None, None, None) is x
    assert calls == ["fp8", "fp8", "base"]
