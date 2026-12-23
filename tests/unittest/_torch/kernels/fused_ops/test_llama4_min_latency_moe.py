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

import pytest
import torch
import torch.nn.functional as F

import tensorrt_llm  # noqa: F401

NUM_EXPERTS = 128
HIDDEN_SIZE = 5120
INTER_SIZE = 1024
EXPERT = 5


def test_llama4_moe_min_latency_negative_top_logit():
    """The router score must use the top logit itself, even when it is negative.

    Regression test: the kernel flips the magnitude bits of negative BF16
    logits so an integer max selects the top expert, but it did not undo the
    flip before computing sigmoid(top_logit). A top logit of -1.0 was decoded
    as -3.984375, so the output was scaled by sigmoid(-3.984375) instead of
    sigmoid(-1.0). The second token has a positive top logit and guards the
    decode path that was already correct.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU")
    major, _ = torch.cuda.get_device_capability()
    if not 9 <= major < 12:
        pytest.skip("llama4_moe_tp8ep1_min_latency requires SM90 to SM11x")

    device = "cuda"
    fp8 = torch.float8_e4m3fn

    # One nonzero input element per token, so the expected output is analytic.
    inputs = torch.zeros(2, HIDDEN_SIZE, dtype=fp8, device=device)
    inputs[:, 0] = 1.0

    # Expert 5 is the top expert for both tokens. Every other logit is -8.0,
    # so the first token's top logit is negative.
    top_logits = torch.tensor([-1.0, 2.0], dtype=torch.bfloat16, device=device)
    router_logits = torch.full(
        (2, NUM_EXPERTS), -8.0, dtype=torch.bfloat16, device=device)
    router_logits[:, EXPERT] = top_logits

    # The kernel hardcodes the expert count and sizes, so the weight tensors
    # keep their full shapes. Only expert 5 has nonzero weights: its linear
    # and gate rows both read input element 0, and its FC2 row 0 reads
    # intermediate element 0.
    fc1_weights = torch.zeros(
        NUM_EXPERTS, 2 * INTER_SIZE, HIDDEN_SIZE, dtype=fp8, device=device)
    fc1_weights[EXPERT, 0, 0] = 1.0
    fc1_weights[EXPERT, INTER_SIZE, 0] = 1.0
    fc2_weights = torch.zeros(
        NUM_EXPERTS, HIDDEN_SIZE, INTER_SIZE, dtype=fp8, device=device)
    fc2_weights[EXPERT, 0, 0] = 1.0

    # Amplify by 16 before the intermediate FP8 rounding and divide it back
    # out in the FC2 dequant scale, so the small negative-logit score does
    # not round to a coarse FP8 value.
    quant_scales = [
        torch.ones(NUM_EXPERTS, dtype=torch.float32, device=device),
        torch.tensor(16.0, dtype=torch.float32, device=device),
        torch.full((NUM_EXPERTS, ), 1.0 / 16.0, dtype=torch.float32, device=device),
        torch.tensor(1.0, dtype=torch.float32, device=device),
    ]

    output = torch.ops.trtllm.llama4_moe_tp8ep1_min_latency(
        inputs, router_logits, fc1_weights, fc2_weights, quant_scales)

    score = torch.sigmoid(top_logits.float())
    expected = (F.silu(score) * score * 16.0).to(fp8).float() / 16.0
    torch.testing.assert_close(output[:, 0].float(), expected, rtol=0, atol=5e-3)
    assert torch.count_nonzero(output[:, 1:]) == 0
