# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import math
import os
from typing import Tuple

import pytest
import torch
from _torch.helpers import calc_diff
from utils.util import skip_pre_hopper

from tensorrt_llm._torch.autotuner import (AutoTuner, AutoTunerProfilingCache,
                                           AutoTunerStatistics)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


@skip_pre_hopper
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_cute_dsl", [True, False])
def test_fp8_linear(dtype, use_cute_dsl, monkeypatch):
    SEQ_LEN = 10
    HIDDEN_SIZE = 128
    OUTPUT_SIZE = 256
    torch.manual_seed(0)
    x = torch.randn((SEQ_LEN, HIDDEN_SIZE), dtype=dtype).cuda()
    x_fp8, x_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(x)
    x_fp8 = x_fp8.view(torch.float8_e4m3fn)
    x_scale = x_scale.float().squeeze()
    w = torch.randn((OUTPUT_SIZE, HIDDEN_SIZE), dtype=dtype).cuda()
    w_fp8, w_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(w)
    w_fp8 = w_fp8.view(torch.float8_e4m3fn)
    w_scale = w_scale.float().squeeze()

    monkeypatch.setenv("USE_CUTE_DSL_FP8_PER_TENSOR_MM",
                       "1" if use_cute_dsl else "0")
    qc = QuantConfig(quant_algo=QuantAlgo.FP8)
    l0 = Linear(in_features=HIDDEN_SIZE,
                out_features=OUTPUT_SIZE,
                bias=False,
                dtype=dtype,
                quant_config=qc)
    assert l0.weight.dtype == torch.float8_e4m3fn
    l0.load_weights([{
        'weight': w_fp8,
        'weight_scale': w_scale,
        'input_scale': x_scale
    }])
    l0.cuda()
    torch.testing.assert_close(l0.weight, w_fp8)
    torch.testing.assert_close(l0.weight_scale, w_scale)
    torch.testing.assert_close(l0.input_scale, x_scale)

    with torch.inference_mode():
        output = l0.forward(x)

    # torch run
    def ref_quant(x_, x_scale_):
        x_ = x_.float()
        finfo = torch.finfo(torch.float8_e4m3fn)
        inv_scale = x_scale_.reciprocal()
        x_fp8_ = (x_ * inv_scale).clamp(min=finfo.min, max=finfo.max)
        return x_fp8_.to(torch.float8_e4m3fn)

    def ref_linear():
        ref_x_fp8 = ref_quant(x, x_scale)
        # Align cublaslt workspace size with trtllm's 32MB.
        # Details see in test_scaled_mm.py
        old_env = os.environ.get("CUBLASLT_WORKSPACE_SIZE", "")
        os.environ["CUBLASLT_WORKSPACE_SIZE"] = f"{32*1024}"
        ref_output = torch._scaled_mm(ref_x_fp8,
                                      w_fp8.t(),
                                      out_dtype=dtype,
                                      scale_a=x_scale,
                                      scale_b=w_scale,
                                      use_fast_accum=True,
                                      bias=l0.bias)
        os.environ["CUBLASLT_WORKSPACE_SIZE"] = old_env
        return ref_output

    with torch.inference_mode():
        ref_output = ref_linear()

    # compare
    torch.cuda.synchronize()
    torch.testing.assert_close(output, ref_output)


def _make_per_tensor_fp8_inputs(
    m: int, n: int, k: int, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor]:
    torch.random.manual_seed(0)
    # Keep GEMM outputs O(1) so FP8 scales stay well above underflow and
    # element-wise tolerances are meaningful.
    a = torch.randn((m, k), device='cuda', dtype=dtype)
    b = torch.randn((n, k), device='cuda', dtype=dtype) / math.sqrt(k)

    a_fp8, a_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(a)
    b_fp8, b_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(b)
    a_scale = a_scale.to(torch.float32)
    b_scale = b_scale.to(torch.float32)

    expected_unquant = a.float() @ b.float().t()
    expected_dequant = (a_fp8.float() * a_scale) @ (b_fp8.float() * b_scale).t()
    return a_fp8, b_fp8, a_scale, b_scale, expected_unquant, expected_dequant


def _assert_per_tensor_fp8_close(output: torch.Tensor,
                                 expected_unquant: torch.Tensor,
                                 expected_dequant: torch.Tensor,
                                 msg: str) -> None:
    assert torch.isfinite(output).all(), msg
    diff = calc_diff(output, expected_unquant)
    assert diff < 3e-3, f"{msg}: calc_diff={diff:.3e}"
    torch.testing.assert_close(output.float(),
                               expected_dequant,
                               rtol=2e-2,
                               atol=2e-2,
                               msg=msg)


@pytest.mark.skipif(
    get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The test requires SM107 and SM107 CuTe DSL support.",
)
@pytest.mark.parametrize(
    "m,k,n,dtype,use_tvm_ffi",
    [
        pytest.param(7, 7168, 2112, torch.bfloat16, True, id="7-7168-2112"),
        pytest.param(
            4096, 7168, 2112, torch.bfloat16, True, id="4096-7168-2112"),
        pytest.param(7, 512, 32768, torch.bfloat16, True, id="7-512-32768"),
        pytest.param(
            4096, 512, 32768, torch.bfloat16, True, id="4096-512-32768"),
        pytest.param(7, 1024, 1024, torch.bfloat16, True, id="7-1024-1024"),
        pytest.param(
            4096, 1024, 1024, torch.bfloat16, True, id="4096-1024-1024"),
        pytest.param(7, 7168, 2112, torch.float16, True, id="fp16-7-7168-2112"),
        pytest.param(
            7, 1024, 1024, torch.bfloat16, False, id="no-tvm-ffi-7-1024-1024"),
    ],
)
def test_cute_dsl_per_tensor_fp8(m: int, k: int, n: int, dtype: torch.dtype,
                                 use_tvm_ffi: bool):
    a_fp8, b_fp8, a_scale, b_scale, expected_unquant, expected_dequant = (
        _make_per_tensor_fp8_inputs(m, n, k, dtype))

    with torch.inference_mode():
        output = torch.ops.trtllm.cute_dsl_fp8_per_tensor_gemm_rubin(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            output_dtype=dtype,
            use_tvm_ffi=use_tvm_ffi,
        )

    _assert_per_tensor_fp8_close(
        output,
        expected_unquant,
        expected_dequant,
        f"m={m}, k={k}, n={n}, dtype={dtype}, use_tvm_ffi={use_tvm_ffi}",
    )


@pytest.mark.skipif(
    get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The test requires SM107 and SM107 CuTe DSL support.",
)
@pytest.mark.parametrize(
    "m,dtype",
    [
        pytest.param(7, torch.bfloat16, id="small-m-bf16"),
        pytest.param(256, torch.float16, id="large-m-fp16"),
    ],
)
def test_cute_dsl_per_tensor_fp8_tactics(m: int, dtype: torch.dtype,
                                         monkeypatch: pytest.MonkeyPatch):
    k, n = 7168, 2112
    a_fp8, b_fp8, a_scale, b_scale, expected_unquant, expected_dequant = (
        _make_per_tensor_fp8_inputs(m, n, k, dtype))

    tuner = AutoTuner.get()
    monkeypatch.setattr(tuner, "profiling_cache", AutoTunerProfilingCache())
    monkeypatch.setattr(tuner, "_keys_profiled_in_process", set())
    monkeypatch.setattr(tuner, "_primed_cached_tactics", set())
    if hasattr(tuner, "_pool_build_keys"):
        monkeypatch.setattr(tuner, "_pool_build_keys", set())
    monkeypatch.setattr(tuner, "stats", AutoTunerStatistics())
    monkeypatch.setattr(tuner, "nvmmh_config", None)

    with tuner.capture() as capture, torch.inference_mode():
        torch.ops.trtllm.cute_dsl_fp8_per_tensor_gemm_rubin(
            a_fp8,
            b_fp8,
            a_scale,
            b_scale,
            output_dtype=dtype,
            use_tvm_ffi=True,
        )

    tactics_list = list(capture)
    assert tactics_list

    for tactic_idx, tactic in enumerate(tactics_list):
        runner, tactic_value = tactic[0]
        runner_name = runner.__class__.__name__

        with tuner.replay(tactic), torch.inference_mode():
            output = torch.ops.trtllm.cute_dsl_fp8_per_tensor_gemm_rubin(
                a_fp8,
                b_fp8,
                a_scale,
                b_scale,
                output_dtype=dtype,
                use_tvm_ffi=True,
            )

        _assert_per_tensor_fp8_close(
            output,
            expected_unquant,
            expected_dequant,
            f"Tactic {tactic_idx + 1}/{len(tactics_list)}: "
            f"{runner_name} tactic={tactic_value}",
        )
