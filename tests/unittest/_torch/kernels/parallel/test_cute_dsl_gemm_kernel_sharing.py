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
"""Tuning the CuTe DSL FP8 block-scale GEMM, BF16 BMMs and NVFP4 GEMM shares their kernels between
the processes that share JIT builds: the kernel one process compiled is loaded by another, and a
process whose GPU holds another number of clusters compiles its own."""

import sys
from pathlib import Path

import pytest
import torch
from _torch.helpers import per_block_cast_to_fp8
from utils.util import getSMVersion

import tensorrt_llm._jit_share as jit_share
import tensorrt_llm._torch.cute_dsl_utils as cute_dsl_utils
from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLBf16BlackwellBmmFp8OutRunner,
        CuteDSLBf16BlackwellBmmRunner,
        CuteDSLFp8BlackwellRunner,
        CuteDSLNVFP4BlackwellRunner,
    )
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import NVFP4GemmUnifiedRunner


def _fp8_gemm():
    a = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16) / 512
    b = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16) / 512
    a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
    b_fp8, b_sf = per_block_cast_to_fp8(b)
    return (
        CuteDSLFp8BlackwellRunner,
        CuteDSLFp8BlackwellRunner,
        lambda: torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(a_fp8, b_fp8, a_sf, b_sf),
    )


def _bf16_bmm():
    a = torch.randn((4, 64, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((4, 256, 512), device="cuda", dtype=torch.bfloat16)

    def run():
        out = torch.empty((4, 64, 256), device="cuda", dtype=torch.bfloat16)
        torch.ops.trtllm.cute_dsl_bf16_bmm_blackwell(a, b, out)
        return out

    return CuteDSLBf16BlackwellBmmRunner, CuteDSLBf16BlackwellBmmRunner, run


def _bf16_bmm_fp8out():
    a = torch.randn((4, 64, 512), device="cuda", dtype=torch.bfloat16) / 16
    b = torch.randn((4, 256, 512), device="cuda", dtype=torch.bfloat16) / 16

    def run():
        out = torch.empty((4, 64, 256), device="cuda", dtype=torch.float8_e4m3fn)
        torch.ops.trtllm.cute_dsl_bf16_bmm_fp8out_blackwell(a, b, out)
        return out.view(torch.uint8)

    return CuteDSLBf16BlackwellBmmFp8OutRunner, CuteDSLBf16BlackwellBmmFp8OutRunner, run


def _nvfp4_gemm():
    x = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16)
    x_global = (448 * 6) / x.abs().max().float()
    w_global = (448 * 6) / w.abs().max().float()
    x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_global, 16, False)
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_global, 16, False)
    alpha = 1.0 / (x_global * w_global)
    return (
        NVFP4GemmUnifiedRunner,
        CuteDSLNVFP4BlackwellRunner,
        lambda: torch.ops.trtllm.nvfp4_gemm(
            x_fp4, w_fp4, x_sf, w_sf, alpha, torch.bfloat16, allowed_backends="cutedsl"
        ),
    )


@pytest.mark.skipif(sys.version_info < (3, 12), reason="cutlass-dsl requires Python 3.12+")
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.skipif(
    getSMVersion() not in (100, 103), reason="The CuTe DSL kernels are for SM100 and SM103"
)
@pytest.mark.parametrize(
    "make",
    [_fp8_gemm, _bf16_bmm, _bf16_bmm_fp8out, _nvfp4_gemm],
    ids=["fp8_gemm", "bf16_bmm", "bf16_bmm_fp8out", "nvfp4_gemm"],
)
@torch.inference_mode()
def test_tuning_shares_cute_dsl_kernels(
    make, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With shared JIT builds, the kernel one tuning compiled is exported to the share directory,
    and another process (a new tuner and kernel cache here) loads it instead of compiling it. The
    loaded kernel gives the same bits. A process that keeps SMs out of persistent grids compiles
    its own kernel: the kernel's cluster count is part of its name."""
    torch.manual_seed(0)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(jit_share._LOG_ENV, "1")
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    tuned_class, cache_class, run = make()
    # One tactic: one kernel to compile, then to load.
    all_tactics = tuned_class.get_valid_tactics
    monkeypatch.setattr(
        tuned_class,
        "get_valid_tactics",
        lambda self, *args, **kwargs: all_tactics(self, *args, **kwargs)[:1],
    )

    def tune_in_a_new_process() -> torch.Tensor:
        monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
        monkeypatch.setattr(cache_class, "kernel_cache", {})
        with autotune():
            out = run()
        assert isinstance(cache_class.kernel_cache, jit_share.SharedKernelCache)
        return out

    compiled = tune_in_a_new_process()
    loaded = tune_in_a_new_process()
    monkeypatch.setattr(cute_dsl_utils, "_sm_reserve", 8)
    tune_in_a_new_process()
    torch.cuda.synchronize()
    actions = [
        line.split()[2]
        for log in (tmp_path / "log").glob("*.txt")
        for line in log.read_text().splitlines()
    ]
    assert actions == ["cute-built", "cute-loaded", "cute-built"], actions
    assert torch.equal(loaded, compiled)
