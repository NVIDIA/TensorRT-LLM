# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize(
    "k_n",
    [(7168, 2112), (8192, 8192), (8192, 57344), (28672, 8192)],
)
@pytest.mark.parametrize(
    "m",
    [1, 8, 16],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16],
)
def test_cublas_mm(dtype, m, k_n):
    k, n = k_n
    torch.random.manual_seed(0)
    shape_x = (m, k)
    shape_w = (n, k)
    x = torch.randn(shape_x, device="cuda").to(dtype)
    w = torch.randn(shape_w, device="cuda").to(dtype)
    output = torch.ops.trtllm.cublas_mm(
        x,
        w.t(),
        bias=None,
        out_dtype=None,
    )
    ref = torch.matmul(x, w.t())
    np.testing.assert_allclose(ref.float().cpu(), output.float().cpu(), atol=0.01, rtol=0.01)


# The first and last M of each SM120 algo table range (hidden 2560: m 33-64, hidden 1536: m 17-64).
@pytest.mark.parametrize("m,k", [(33, 2560), (64, 2560), (17, 1536), (64, 1536)])
def test_cublas_mm_lm_head(m, k):
    """Gemma tied lm_head shapes, which have algo table entries on SM120."""
    n = 262144
    torch.random.manual_seed(0)
    x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
    w = (torch.randn((n, k), device="cuda") * 0.02).to(torch.bfloat16)
    output = torch.ops.trtllm.cublas_mm(x, w.t(), bias=None, out_dtype=None)
    ref = torch.matmul(x, w.t())
    torch.testing.assert_close(output.float(), ref.float(), atol=0.01, rtol=0.01)


@pytest.mark.parametrize(
    "k_n",
    [(7168, 256)],
)
@pytest.mark.parametrize(
    "m",
    [1, 8, 512, 1024],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16],
)
def test_cublas_mm_out_fp32(dtype, m, k_n):
    k, n = k_n
    torch.random.manual_seed(44)
    shape_x = (m, k)
    shape_w = (n, k)
    x = torch.randn(shape_x, device="cuda").to(dtype)
    w = torch.randn(shape_w, device="cuda").to(dtype)
    output = torch.ops.trtllm.cublas_mm(
        x,
        w.t(),
        bias=None,
        out_dtype=torch.float32,
    )
    ref = F.linear(x.float(), w.float())
    np.testing.assert_allclose(ref.float().cpu(), output.float().cpu(), atol=0.01, rtol=0.01)


@pytest.mark.parametrize("m", [1, 2, 3, 8, 16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cublas_mm_tuned_graph(m, use_bias):
    from tensorrt_llm._torch.autotuner import autotune

    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("BF16 tactic tuning requires SM121")
    torch.manual_seed(19)
    x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(384, device="cuda", dtype=x.dtype) if use_bias else None
    with autotune():
        output = torch.ops.trtllm.cublas_mm_tuned(x, w.t(), bias, None)
    ref = F.linear(x.float(), w.float(), bias.float() if use_bias else None)
    torch.testing.assert_close(output.float(), ref, atol=0.25, rtol=0.02)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.ops.trtllm.cublas_mm_tuned(x, w.t(), bias, None)
    graph.replay()
    torch.testing.assert_close(captured, output)


@pytest.mark.parametrize("m", [1, 8])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cublas_mm_tactic_zero_matches_cublas_mm(m, use_bias):
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("BF16 tactics are only used on SM121")
    torch.manual_seed(23)
    # The SM121 table has no entry for this shape, so today's choice is cuBLASLt's own.
    x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(384, device="cuda", dtype=x.dtype) if use_bias else None
    expected = torch.ops.trtllm.cublas_mm(x, w.t(), bias, None)
    actual = torch.ops.trtllm.cublas_mm_tactic(x, w.t(), bias, None, 0, None, 0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# (4096, 4096) has an SM121 table entry for M <= 8, so tactic 0 there is the table algorithm.
# K = 14336 is where cuBLASLt offers split-K candidates.
@pytest.mark.parametrize("n,k", [(384, 256), (4096, 4096), (4096, 14336)])
@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cublas_mm_every_tactic(m, n, k, use_bias):
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("BF16 tactics are only used on SM121")
    torch.manual_seed(31)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") / k**0.5).to(torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=x.dtype) if use_bias else None
    ref = F.linear(x.float(), w.float(), bias.float() if use_bias else None)
    num_tactics = torch.ops.trtllm.cublas_mm_num_tactics(x, w.t(), bias)
    assert num_tactics >= 1
    for tactic in range(num_tactics):
        output = torch.ops.trtllm.cublas_mm_tactic(x, w.t(), bias, None, 0, None, tactic)
        torch.testing.assert_close(
            output.float(),
            ref,
            atol=1e-2,
            rtol=1e-2,
            msg=lambda msg, t=tactic: f"tactic {t}: {msg}",
        )
    expected = torch.ops.trtllm.cublas_mm(x, w.t(), bias, None)
    actual = torch.ops.trtllm.cublas_mm_tactic(x, w.t(), bias, None, 0, None, 0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("case", ["unaligned", "m2", "m17"])
def test_cublas_mm_tuned_fallback(case):
    from tensorrt_llm._torch.autotuner import autotune

    torch.manual_seed(29)
    if case == "unaligned":
        # A 16-byte offset keeps cuBLASLt's own alignment but fails the 256-byte guard.
        x = torch.randn(256 + 8, device="cuda", dtype=torch.bfloat16)[8:].view(1, 256)
    else:
        # Only M = 1 is tuned, so a larger M runs cublas_mm's choice, also while tuning.
        x = torch.randn(int(case[1:]), 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16)
    expected = torch.ops.trtllm.cublas_mm(x, w.t(), None, None)
    with autotune():
        actual = torch.ops.trtllm.cublas_mm_tuned(x, w.t(), None, None)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_cublas_mm_tuned_tunes_m1_from_large_m():
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import CublasLtBF16GemmRunner

    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("BF16 tactic tuning requires SM121")
    torch.manual_seed(37)
    # A shape no other test tunes, so a warmup batch of M = 64 must tune M = 1 by itself.
    x = torch.randn(64, 320, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(448, 320, device="cuda", dtype=torch.bfloat16)
    expected = torch.ops.trtllm.cublas_mm(x, w.t(), None, None)
    with autotune():
        actual = torch.ops.trtllm.cublas_mm_tuned(x, w.t(), None, None)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    runner = CublasLtBF16GemmRunner(0, None, False)
    hit, *_ = AutoTuner.get().profiling_cache.search_cache(
        "trtllm::cublas_mm_tuned::bf16",
        [runner],
        (torch.Size([1, 320]), w.t().shape),
        runner.tuning_config,
    )
    assert hit, "M = 1 was not tuned"


def test_cublas_mm_tuned_runs_chosen_tactic(monkeypatch):
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import CublasLtBF16GemmRunner

    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("BF16 tactic tuning requires SM121")
    forward = CublasLtBF16GemmRunner.forward
    tactics = []

    def recording_forward(self, inputs, tactic=-1, **kwargs):
        tactics.append(tactic)
        return forward(self, inputs, tactic=tactic, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", lambda self, *args, **kwargs: (None, 1))
    monkeypatch.setattr(CublasLtBF16GemmRunner, "forward", recording_forward)
    w = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16)
    x1 = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    x64 = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    torch.ops.trtllm.cublas_mm_tuned(x1, w.t(), None, None)
    with autotune():
        torch.ops.trtllm.cublas_mm_tuned(x64, w.t(), None, None)
    # M = 1 runs the chosen tactic, and a larger M while tuning runs cublas_mm's choice.
    assert tactics == [1, -1]


if __name__ == "__main__":
    test_cublas_mm(torch.float16, 12, (8192, 10240))
