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

import sys
from collections import defaultdict
from typing import Any, List, Tuple

import pytest
import torch
from _torch.helpers import (assert_autotuned, assert_autotuner_cache_hit,
                            calc_diff, isolate_autotuner_cache)
from utils.util import skip_pre_blackwell

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._torch.autotuner import autotune
from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
    CudaCoreNVFP4Runner, NVFP4GemmUnifiedRunner, _map_nvfp4_gemm_tuning_bucket,
    _nvfp4_gemm_tuning_buckets)
from tensorrt_llm._torch.cute_dsl_utils import (IS_CUTLASS_DSL_AVAILABLE,
                                                IS_CUTLASS_DSL_RUBIN_AVAILABLE)
from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
from tensorrt_llm._torch.locality_domain_utils import is_locality_domain_enabled
from tensorrt_llm._torch.modules.linear import (Linear, WeightMode,
                                                WeightsLoadingConfig)
from tensorrt_llm._torch.modules.swiglu import swiglu
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, model_extra_attrs
from tensorrt_llm._utils import get_sm_version, is_sm_120f
from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

scaling_vector_size = 16


def _cap_valid_tactics(monkeypatch: pytest.MonkeyPatch,
                       runner_cls: type,
                       max_tactics: int = 2,
                       *,
                       diverse_key: Any = None) -> None:
    """Limit a runner's valid tactics to keep autotune wiring tests fast while
    still executing real tactic generation and multi-tactic profiling."""
    orig = runner_cls.get_valid_tactics

    def capped(self, inputs, profile, **kwargs):
        tactics = orig(self, inputs, profile, **kwargs)
        if diverse_key is None or len(tactics) <= max_tactics:
            return tactics[:max_tactics]
        selected = []
        seen_keys = set()
        for tactic in tactics:
            key = diverse_key(tactic)
            if key not in seen_keys:
                seen_keys.add(key)
                selected.append(tactic)
                if len(selected) == max_tactics:
                    return selected
        for tactic in tactics:
            if tactic not in selected:
                selected.append(tactic)
                if len(selected) == max_tactics:
                    break
        return selected

    monkeypatch.setattr(runner_cls, "get_valid_tactics", capped)


def _cap_cutedsl_nvfp4_tactics(monkeypatch: pytest.MonkeyPatch,
                               max_tactics: int = 2) -> None:
    if not IS_CUTLASS_DSL_AVAILABLE:
        return
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    if hasattr(cute_dsl_custom_ops, "CuteDSLNVFP4BlackwellRunner"):
        # Preserve both swap_ab orientations when both are valid (128 < M < 256).
        _cap_valid_tactics(
            monkeypatch,
            cute_dsl_custom_ops.CuteDSLNVFP4BlackwellRunner,
            max_tactics=max_tactics,
            diverse_key=lambda t: t[2]
            if isinstance(t, tuple) and len(t) > 2 else t,
        )
    if IS_CUTLASS_DSL_RUBIN_AVAILABLE and hasattr(cute_dsl_custom_ops,
                                                  "CuteDSLNVFP4RubinLinear"):
        _cap_valid_tactics(monkeypatch,
                           cute_dsl_custom_ops.CuteDSLNVFP4RubinLinear,
                           max_tactics=max_tactics)


def _build_nvfp4_linear(
    seq_len: int,
    output_size: int,
    hidden_size: int,
    dtype: torch.dtype,
    allowed_backends: List[str],
) -> Tuple[Linear, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor]:
    torch.manual_seed(0)

    x = torch.randn((seq_len, hidden_size), dtype=dtype, device="cuda")
    x_sf_global = (448 * 6) / x.abs().max().float()

    w = torch.randn((output_size, hidden_size), dtype=dtype, device="cuda")
    w_sf_global = (448 * 6) / w.abs().max().float()
    w_fp4, w_sf_block = torch.ops.trtllm.fp4_quantize(w, w_sf_global,
                                                      scaling_vector_size,
                                                      False)

    qc = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    l_fp4 = Linear(in_features=hidden_size,
                   out_features=output_size,
                   bias=False,
                   dtype=dtype,
                   quant_config=qc,
                   nvfp4_allowed_backends=allowed_backends)

    assert l_fp4.weight.dtype == fp4_utils.float4_e2m1x2
    assert l_fp4.weight_scale.dtype == fp4_utils.float4_sf_dtype

    w_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
        w_sf_block.cpu().view(pad_up(output_size, 128), -1))

    l_fp4.load_weights([{
        'input_scale':
        1.0 / x_sf_global.cpu(),  # Simulates amax/(448*6) in modelopt ckpt
        'weight':
        w_fp4.cpu(),
        'weight_scale':
        w_sf_block_unswizzled.view(
            torch.float8_e4m3fn),  # Simulates float8_e4m3fn in modelopt ckpt
        'weight_scale_2':
        1.0 / w_sf_global.cpu()  # Simulates amax/(448*6) in modelopt ckpt
    }])
    l_fp4 = l_fp4.cuda()

    torch.testing.assert_close(l_fp4.weight, w_fp4)
    torch.testing.assert_close(l_fp4.input_scale[0], x_sf_global)
    torch.testing.assert_close(l_fp4.weight_scale, w_sf_block)
    alpha_ref = 1.0 / (w_sf_global * x_sf_global)
    torch.testing.assert_close(l_fp4.alpha[0], alpha_ref)
    return l_fp4, x, x_sf_global, w_fp4, w_sf_block, alpha_ref


def _quantize_nvfp4_operands(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor]:
    torch.manual_seed(seed)
    x = torch.randn((m, k), dtype=dtype, device="cuda")
    w = torch.randn((n, k), dtype=dtype, device="cuda")
    x_sf_global = (448 * 6) / x.abs().max().float()
    w_sf_global = (448 * 6) / w.abs().max().float()
    with torch.inference_mode():
        x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_sf_global,
                                                    scaling_vector_size, False)
        w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_sf_global,
                                                    scaling_vector_size, False)
        alpha = (1.0 / (w_sf_global * x_sf_global)).to(torch.float32).reshape(1)
    return x_fp4, w_fp4, x_sf, w_sf, alpha


def _sm100_nvfp4_tile_shape_tactics(runner: Any,
                                    inputs: List[torch.Tensor]) -> List[Tuple]:
    """Select one representative tactic per distinct MMA tile shape plus
    multicast cluster variants from the runner's valid tactics."""
    valid = runner.get_valid_tactics(inputs, None)
    assert valid
    valid_set = set(valid)
    swap_ab = valid[0][2]
    selected: List[Tuple] = []

    for mma_tiler_mn in (
        (128, 64),
        (128, 128),
        (128, 192),
        (128, 256),
        (256, 64),
        (256, 128),
        (256, 192),
        (256, 256),
    ):
        cluster = (mma_tiler_mn[0] // 128, 1)
        tactic = (mma_tiler_mn, cluster, swap_ab, False)
        assert tactic in valid_set, f"Missing expected tactic {tactic}"
        selected.append(tactic)

    for mma_tiler_mn in ((128, 128), (256, 128)):
        tactic = (mma_tiler_mn, (2, 2), swap_ab, False)
        assert tactic in valid_set, f"Missing multicast tactic {tactic}"
        selected.append(tactic)

    return selected


@skip_pre_blackwell
@pytest.mark.parametrize(
    "dtype,mnk,use_autotune",
    [
        pytest.param(torch.float16, (1, 192, 128), False, id="fp16-1-192-128"),
        pytest.param(torch.bfloat16, (1, 192, 128), False, id="bf16-1-192-128"),
        pytest.param(
            torch.float16, (128, 7168, 16384), False, id="fp16-128-7168-16384"),
        pytest.param(
            torch.bfloat16,
            (128, 7168, 16384), False, id="bf16-128-7168-16384"),
        pytest.param(torch.bfloat16, (8, 2112, 7168),
                     True,
                     id="autotune-bf16-8-2112-7168"),
    ],
)
def test_fp4_linear(dtype: torch.dtype, mnk: Tuple[int, int, int],
                    use_autotune: bool, monkeypatch: pytest.MonkeyPatch):
    seq_len, output_size, hidden_size = mnk
    l_fp4, x, x_sf_global, w_fp4, w_sf_block, alpha_ref = _build_nvfp4_linear(
        seq_len, output_size, hidden_size, dtype, allowed_backends=['cutlass'])

    with torch.inference_mode():
        if use_autotune:
            tuner = isolate_autotuner_cache(monkeypatch)
            with autotune(skip_dynamic_tuning_buckets=True):
                tuned = l_fp4.forward(x)
            assert_autotuned(tuner)
            output = assert_autotuner_cache_hit(tuner, lambda: l_fp4.forward(x))
            torch.testing.assert_close(output, tuned, rtol=0, atol=0)
        else:
            output = l_fp4.forward(x)

        x_fp4, x_sf_block = torch.ops.trtllm.fp4_quantize(
            x, x_sf_global, scaling_vector_size, False)
        output_ref = torch.ops.trtllm.fp4_gemm(
            x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_ref,
            fp4_utils.FP4GemmType.W4A4_NVFP4_NVFP4, dtype)

    torch.cuda.synchronize()
    torch.testing.assert_close(output, output_ref)


@pytest.mark.skipif(sys.version_info < (3, 12),
                    reason="cutlass-dsl 4.1.0 requires Python 3.12+")
@pytest.mark.skipif(
    get_sm_version() not in [100, 103],
    reason="This test is only supported in sm100 and sm103 architecture",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE,
                    reason="cutlass-dsl is not available")
@pytest.mark.parametrize(
    "mnk,use_autotune",
    [
        pytest.param((128, 7168, 16384), False, id="128-7168-16384"),
        pytest.param((128, 2112, 7168), False, id="128-2112-7168"),
        pytest.param((127, 1024, 3200), False, id="127-1024-3200"),
        pytest.param((256, 4096, 2048), False, id="256-4096-2048"),
        pytest.param((128, 2112, 7168), True, id="autotune-128-2112-7168"),
    ],
)
def test_fp4_linear_cute_dsl(mnk: Tuple[int, int, int], use_autotune: bool,
                             monkeypatch: pytest.MonkeyPatch):
    dtype = torch.bfloat16
    seq_len, output_size, hidden_size = mnk
    l_fp4, x, x_sf_global, w_fp4, w_sf_block, alpha_ref = _build_nvfp4_linear(
        seq_len, output_size, hidden_size, dtype, allowed_backends=['cutedsl'])

    with torch.inference_mode():
        if use_autotune:
            tuner = isolate_autotuner_cache(monkeypatch)
            _cap_cutedsl_nvfp4_tactics(monkeypatch, max_tactics=2)
            with autotune(skip_dynamic_tuning_buckets=True):
                tuned = l_fp4.forward(x)
            assert_autotuned(tuner)
            output = assert_autotuner_cache_hit(tuner, lambda: l_fp4.forward(x))
            torch.testing.assert_close(output, tuned, rtol=0, atol=0)
        else:
            output = l_fp4.forward(x)

        x_fp4, x_sf_block = torch.ops.trtllm.fp4_quantize(
            x, x_sf_global, scaling_vector_size, False)
        output_ref = torch.ops.trtllm.fp4_gemm(
            x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_ref,
            fp4_utils.FP4GemmType.W4A4_NVFP4_NVFP4, dtype)

    torch.cuda.synchronize()
    torch.testing.assert_close(output, output_ref)


@skip_pre_blackwell
@pytest.mark.parametrize(
    "mnk",
    [
        pytest.param((7, 4096, 4096), id="small-odd-m-all-backends"),
        pytest.param((128, 2112, 7168), id="medium-m-non128-n"),
        pytest.param((192, 4096, 4096), id="mid-m-both-swap-ab"),
        pytest.param((256, 4096, 8192), id="large-m-long-k-prefetch"),
        pytest.param((128, 16384, 128), id="wide-n-short-k"),
    ],
)
def test_nvfp4_gemm_unified_all_tactics(mnk: Tuple[int, int, int],
                                        monkeypatch: pytest.MonkeyPatch):
    """Test nvfp4_gemm auto backend selection and per-backend tactic replay."""
    from tensorrt_llm._torch.autotuner import OptimizationProfile
    from tensorrt_llm._torch.cublaslt_utils import IS_CUBLASLT_AVAILABLE
    from tensorrt_llm._torch.custom_ops import torch_custom_ops

    seq_len, output_size, hidden_size = mnk
    dtype = torch.bfloat16
    x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_tensor = (
        _quantize_nvfp4_operands(seq_len, output_size, hidden_size, dtype))

    allowed_backends = 'cutlass,cublaslt,cuda_core,cutedsl'
    tuner = isolate_autotuner_cache(monkeypatch)
    # Full CuTe DSL tile/cluster/prefetch coverage is tested deterministically
    # by test_nvfp4_gemm_cutedsl_tile_shapes and test_nvfp4_gemm_cutedsl_split_k.
    _cap_cutedsl_nvfp4_tactics(monkeypatch, max_tactics=2)

    with torch.inference_mode():
        output_ref = torch.ops.trtllm.nvfp4_gemm(act_fp4=x_fp4,
                                                 weight=w_fp4,
                                                 act_sf=x_sf_block,
                                                 weight_scale=w_sf_block,
                                                 alpha=alpha_tensor,
                                                 output_dtype=dtype,
                                                 output_buffer_kind=0,
                                                 allowed_backends='cutlass')

        with autotune(skip_dynamic_tuning_buckets=True):
            output_auto = torch.ops.trtllm.nvfp4_gemm(
                act_fp4=x_fp4,
                weight=w_fp4,
                act_sf=x_sf_block,
                weight_scale=w_sf_block,
                alpha=alpha_tensor,
                output_dtype=dtype,
                output_buffer_kind=0,
                allowed_backends=allowed_backends)
        assert_autotuned(tuner)
        output_cached = assert_autotuner_cache_hit(
            tuner,
            lambda: torch.ops.trtllm.nvfp4_gemm(act_fp4=x_fp4,
                                                weight=w_fp4,
                                                act_sf=x_sf_block,
                                                weight_scale=w_sf_block,
                                                alpha=alpha_tensor,
                                                output_dtype=dtype,
                                                output_buffer_kind=0,
                                                allowed_backends=
                                                allowed_backends),
        )

    sm_version = get_sm_version()
    if sm_version == 107 or (sm_version in (100, 103) and hidden_size >= 4096
                             and output_size <= 512):
        atol = 0.05 * output_ref.float().pow(2).mean().sqrt().item()
    else:
        atol = 0.15

    torch.cuda.synchronize()
    torch.testing.assert_close(output_cached, output_auto, rtol=0, atol=0)
    torch.testing.assert_close(output_auto, output_ref, rtol=1e-2, atol=atol)

    with tuner.capture() as capture, torch.inference_mode():
        torch.ops.trtllm.nvfp4_gemm(act_fp4=x_fp4,
                                    weight=w_fp4,
                                    act_sf=x_sf_block,
                                    weight_scale=w_sf_block,
                                    alpha=alpha_tensor,
                                    output_dtype=dtype,
                                    output_buffer_kind=0,
                                    allowed_backends=allowed_backends)

    entries_by_backend: dict[str, List[Any]] = defaultdict(list)
    for entry in capture:
        _, tactic_pair = entry[0]
        backend_name, _ = tactic_pair
        entries_by_backend[backend_name].append(entry)

    expected_backends = {"cutlass"}
    max_cuda_core_m = torch_custom_ops.CudaCoreNVFP4Runner.MAX_M_DIMENSION
    if seq_len <= max_cuda_core_m:
        expected_backends.add("cuda_core")
        # Also verify the exact upper cutoff MAX_M_DIMENSION + 1 excludes cuda_core.
        x_over, w_over, x_over_sf, w_over_sf, alpha_over = (
            _quantize_nvfp4_operands(max_cuda_core_m + 1, 256, 256, dtype))
        unified_runner = torch_custom_ops.NVFP4GemmUnifiedRunner(
            0, dtype, ["cutlass", "cuda_core"])
        tactics_over = unified_runner.get_valid_tactics(
            [x_over, w_over, x_over_sf, w_over_sf, alpha_over],
            OptimizationProfile())
        assert all(backend != "cuda_core" for backend, _ in tactics_over)
    else:
        assert "cuda_core" not in entries_by_backend
    if IS_CUBLASLT_AVAILABLE:
        cublaslt_tactics = torch_custom_ops.CublasLtFP4GemmRunner(
            0, dtype).get_valid_tactics(
                [x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_tensor],
                OptimizationProfile())
        if cublaslt_tactics:
            expected_backends.add("cublaslt")
    if ((sm_version in (100, 103) and IS_CUTLASS_DSL_AVAILABLE)
            or (sm_version == 107 and IS_CUTLASS_DSL_RUBIN_AVAILABLE)):
        expected_backends.add("cutedsl")
    assert expected_backends.issubset(entries_by_backend.keys()), (
        f"Missing backends: expected {expected_backends}, "
        f"got {set(entries_by_backend.keys())}")
    if (128 < seq_len < 256 and sm_version in (100, 103)
            and IS_CUTLASS_DSL_AVAILABLE):
        orientations = {
            entry[0][1][1][2]
            for entry in entries_by_backend["cutedsl"]
        }
        assert orientations == {False, True}

    total_tactics_tested = 0
    for backend_name, entries in entries_by_backend.items():
        sub_tactics = [entry[0][1][1] for entry in entries]
        assert len(sub_tactics) == len(set(sub_tactics)), (
            f"Duplicate {backend_name} tactics detected: {len(sub_tactics)} "
            f"total vs {len(set(sub_tactics))} unique")
        for entry in entries:
            with tuner.replay(entry), torch.inference_mode():
                output = torch.ops.trtllm.nvfp4_gemm(
                    act_fp4=x_fp4,
                    weight=w_fp4,
                    act_sf=x_sf_block,
                    weight_scale=w_sf_block,
                    alpha=alpha_tensor,
                    output_dtype=dtype,
                    output_buffer_kind=0,
                    allowed_backends=allowed_backends)
            torch.testing.assert_close(output, output_ref, rtol=1e-2, atol=atol)
            total_tactics_tested += 1

    assert total_tactics_tested > 0


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE
                    or get_sm_version() not in (100, 103),
                    reason="Requires SM100/SM103 CuTe DSL")
@pytest.mark.parametrize("m", [7, 300])
def test_nvfp4_gemm_cutedsl_tile_shapes(m: int,
                                        monkeypatch: pytest.MonkeyPatch):
    """Verify all SM100/SM103 CuTe DSL NVFP4 MMA tile shapes, multicast
    clusters, prefetch, and partial-tile M/N boundaries."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    isolate_autotuner_cache(monkeypatch)
    dtype = torch.bfloat16
    runner = cute_dsl_custom_ops.CuteDSLNVFP4BlackwellRunner(dtype)

    # m=300 (swap_ab=False) leaves a partial-M tail on both tile M sizes
    # (128/256), while n=768 divides all tile N sizes (64/128/192/256) and
    # n=352 (divisible by 32 for CUTLASS reference) leaves a tail on all of
    # them. m=7 (swap_ab=True) maps kernel M/N to (n, m), so n=768/352 cover
    # aligned and partial kernel M while m=7 leaves a tail on every tile N.
    for n, k in ((768, 1024), (352, 1024)):
        x_fp4, w_fp4, x_sf, w_sf, alpha = _quantize_nvfp4_operands(m,
                                                                   n,
                                                                   k,
                                                                   dtype,
                                                                   seed=m + n)
        inputs = [x_fp4, w_fp4, x_sf, w_sf, alpha]
        with torch.inference_mode():
            reference = torch.ops.trtllm.nvfp4_gemm_cutlass(*inputs, dtype)
            for tactic in _sm100_nvfp4_tile_shape_tactics(runner, inputs):
                output = runner(inputs, tactic=tactic)
                torch.testing.assert_close(output,
                                           reference,
                                           rtol=1e-2,
                                           atol=0.15,
                                           msg=f"m={m}, n={n}, k={k}, {tactic}")

    # K >= 8192 enables the use_prefetch=True tactics for both 1-CTA and 2-CTA.
    x_fp4, w_fp4, x_sf, w_sf, alpha = _quantize_nvfp4_operands(m,
                                                               768,
                                                               8192,
                                                               dtype,
                                                               seed=m + 8192)
    inputs = [x_fp4, w_fp4, x_sf, w_sf, alpha]
    valid_set = set(runner.get_valid_tactics(inputs, None))
    swap_ab = m <= 128
    with torch.inference_mode():
        reference = torch.ops.trtllm.nvfp4_gemm_cutlass(*inputs, dtype)
        for mma_tiler_mn, cluster in (((128, 128), (1, 1)), ((256, 128), (2,
                                                                          1))):
            tactic = (mma_tiler_mn, cluster, swap_ab, True)
            assert tactic in valid_set, f"Missing prefetch tactic {tactic}"
            output = runner(inputs, tactic=tactic)
            torch.testing.assert_close(output,
                                       reference,
                                       rtol=1e-2,
                                       atol=0.15,
                                       msg=f"prefetch m={m}, {tactic}")


@pytest.mark.skipif(
    get_sm_version() not in [100, 103],
    reason="This test is only supported in Blackwell architecture",
)
@pytest.mark.parametrize(
    "mnk,use_autotune",
    [
        pytest.param((128, 7168, 16384), False, id="128-7168-16384"),
        pytest.param((128, 2112, 7168), False, id="128-2112-7168"),
        pytest.param((127, 1024, 3200), False, id="127-1024-3200"),
        pytest.param((128, 2112, 7168), True, id="autotune-128-2112-7168"),
    ],
)
def test_fp4_linear_cublaslt(mnk: Tuple[int, int, int], use_autotune: bool,
                             monkeypatch: pytest.MonkeyPatch):
    """Test cuBLASLt FP4 GEMM implementation and compare with nvfp4_gemm_cutlass"""
    from tensorrt_llm._torch.cublaslt_utils import IS_CUBLASLT_AVAILABLE
    if not IS_CUBLASLT_AVAILABLE:
        pytest.skip("cuBLASLt FP4 GEMM not available in this build")

    dtype = torch.bfloat16
    seq_len, output_size, hidden_size = mnk
    x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_tensor = (
        _quantize_nvfp4_operands(seq_len, output_size, hidden_size, dtype))

    with torch.inference_mode():
        if use_autotune:
            tuner = isolate_autotuner_cache(monkeypatch)
            with autotune(skip_dynamic_tuning_buckets=True):
                tuned = torch.ops.trtllm.nvfp4_gemm_cublaslt(
                    act_fp4=x_fp4,
                    weight=w_fp4,
                    act_sf=x_sf_block,
                    weight_scale=w_sf_block,
                    alpha=alpha_tensor,
                    output_dtype=dtype)
            assert_autotuned(tuner)
            output_cublaslt = assert_autotuner_cache_hit(
                tuner,
                lambda: torch.ops.trtllm.nvfp4_gemm_cublaslt(
                    act_fp4=x_fp4,
                    weight=w_fp4,
                    act_sf=x_sf_block,
                    weight_scale=w_sf_block,
                    alpha=alpha_tensor,
                    output_dtype=dtype),
            )
            torch.testing.assert_close(output_cublaslt, tuned, rtol=0, atol=0)
        else:
            output_cublaslt = torch.ops.trtllm.nvfp4_gemm_cublaslt(
                act_fp4=x_fp4,
                weight=w_fp4,
                act_sf=x_sf_block,
                weight_scale=w_sf_block,
                alpha=alpha_tensor,
                output_dtype=dtype)

        output_cutlass = torch.ops.trtllm.nvfp4_gemm_cutlass(
            x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_tensor, dtype)

    torch.cuda.synchronize()
    torch.testing.assert_close(output_cublaslt, output_cutlass)


@pytest.mark.skipif(
    get_sm_version() < 100,
    reason="CUDA Core backend requires SM >= 100 (Blackwell or newer)",
)
@pytest.mark.parametrize("mnk", [(1, 4096, 7168), (4, 7168, 16384),
                                 (8, 2112, 7168), (16, 1024, 1024)])
def test_fp4_linear_cuda_core(mnk: Tuple[int, int, int]):
    """Test CUDA Core NVFP4 GEMM implementation on SM >= 100 (M <= 16)"""

    dtype = torch.bfloat16
    seq_len, output_size, hidden_size = mnk
    x_fp4, w_fp4, x_sf_block, w_sf_block, alpha_tensor = (
        _quantize_nvfp4_operands(seq_len, output_size, hidden_size, dtype))

    with torch.inference_mode():
        output_ref = torch.ops.trtllm.nvfp4_gemm(act_fp4=x_fp4,
                                                 weight=w_fp4,
                                                 act_sf=x_sf_block,
                                                 weight_scale=w_sf_block,
                                                 alpha=alpha_tensor,
                                                 output_dtype=dtype,
                                                 output_buffer_kind=0,
                                                 allowed_backends='cutlass')

        output_cuda_core = torch.ops.trtllm.nvfp4_gemm(
            act_fp4=x_fp4,
            weight=w_fp4,
            act_sf=x_sf_block,
            weight_scale=w_sf_block,
            alpha=alpha_tensor,
            output_dtype=dtype,
            output_buffer_kind=0,
            allowed_backends='cuda_core')

    torch.cuda.synchronize()
    torch.testing.assert_close(output_cuda_core,
                               output_ref,
                               rtol=1e-2,
                               atol=0.15)


@pytest.mark.skipif(
    not (89 <= get_sm_version() < 100 or is_sm_120f()),
    reason="Dense Marlin NVFP4 runs on SM89-99 and SM12x family",
)
@pytest.mark.parametrize("quant_algo", [QuantAlgo.NVFP4, QuantAlgo.W4A16_NVFP4])
@pytest.mark.parametrize(
    "mnk",
    [
        (1, 1024, 1024),
        (8, 1024, 2048),
        (128, 2048, 1024),
        (1, 18560, 4096),
        (128, 18560, 4096),
        (1, 4096, 8192),
        (128, 4096, 8192),
        # Non-64-aligned N and/or K (e.g. from TP sharding)
        (8, 2576, 672),
        (128, 2576, 672),
        (8, 2576, 4096),
        (8, 4096, 2576),
        (8, 2576, 544),
        (1, 96, 80),
        (3, 176, 144),
        (128, 928, 1360),
    ])
def test_fp4_linear_marlin(quant_algo, mnk):
    dtype = torch.bfloat16
    if quant_algo == QuantAlgo.NVFP4 and is_sm_120f():
        pytest.skip(
            "Marlin backend shouldn't be used for NVFP4 quant on SM120/121")
    SEQ_LEN, OUTPUT_SIZE, HIDDEN_SIZE = mnk
    torch.manual_seed(0)

    w_float = torch.randn((OUTPUT_SIZE, HIDDEN_SIZE), dtype=torch.float32)
    w_fp4, w_sf_swizzled, w_dequant = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
        w_float,
        scaling_vector_size,
        1,  # ufp8_type=1 (e4m3)
        True,  # is_sf_swizzled_layout=True (modelopt checkpoint native layout)
    )
    assert torch.iinfo(w_sf_swizzled.dtype).bits == 8  # torch.uint8
    w_sf_2d = torch.ops.trtllm.block_scale_interleave_reverse(
        w_sf_swizzled.view(pad_up(OUTPUT_SIZE, 128),
                           -1)).view(torch.float8_e4m3fn)

    with model_extra_attrs({'nvfp4_gemm_allowed_backends': ['marlin']}):
        l_marlin = Linear(
            in_features=HIDDEN_SIZE,
            out_features=OUTPUT_SIZE,
            bias=False,
            dtype=dtype,
            quant_config=QuantConfig(quant_algo=quant_algo),
            nvfp4_allowed_backends=['marlin'],  # key
        )

        # ``float_to_e2m1_and_ufp8sf_scale`` returns ``w_dequant`` that already
        # encodes the per-block FP8 scale. The Marlin BF16-activation path
        # multiplies the kernel output by ``weight_global_scale`` (derived from
        # ``weight_scale_2``); we want that scalar to be 1 so the kernel result
        # matches the reference ``torch.mm(x, w_dequant.T)``. Mirrors the
        # passing GEMM test (test_fp4_gemm.py:453-454, is_bf16_act=True branch).
        l_marlin.load_weights([{
            'weight':
            w_fp4,
            'weight_scale':
            w_sf_2d,
            'weight_scale_2':
            torch.tensor(1.0, dtype=torch.float32),
        }])
        l_marlin = l_marlin.cuda()

        l_marlin.post_load_weights()

        x = torch.randn((SEQ_LEN, HIDDEN_SIZE), dtype=dtype).cuda()

        with torch.inference_mode():
            output = l_marlin(x)

    w_dequant_bf16 = w_dequant.to(dtype).cuda()
    with torch.inference_mode():
        ref_output = torch.mm(x, w_dequant_bf16.T)

    torch.cuda.synchronize()
    torch.testing.assert_close(output, ref_output, atol=0.5, rtol=2e-2)


def _make_nvfp4_inputs_for_bias_test(m, n, k, dtype=torch.bfloat16):
    """Quantize random bf16 act+weight; return (act_fp4, weight_fp4, act_sf, weight_sf, alpha)."""
    torch.manual_seed(0)
    act = torch.randn(m, k, dtype=dtype, device="cuda")
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    act_gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    w_gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    act_fp4, act_sf = torch.ops.trtllm.fp4_quantize(act, act_gs, 16, False,
                                                    True)
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(weight, w_gs, 16, False, True)
    alpha = (1.0 / act_gs * 1.0 / w_gs).to(torch.float32).reshape(())
    return act_fp4, w_fp4, act_sf, w_sf, alpha


@skip_pre_blackwell
@pytest.mark.parametrize("backend", ["cutlass", "cublaslt", "cuda_core"])
@pytest.mark.parametrize("mnk", [(8, 4096, 4096), (252, 2048, 2048),
                                 (1024, 4096, 4096), (4096, 6144, 4096)])
def test_fp4_gemm_bias_per_backend(backend, mnk):
    """Per-backend numerical parity: nvfp4_gemm(bias=B) ≈ nvfp4_gemm(bias=None) + B."""
    m, n, k = mnk
    if backend == "cuda_core" and m > 16:
        pytest.skip("cuda_core backend only supports M <= 16")

    act_fp4, w_fp4, act_sf, w_sf, alpha = _make_nvfp4_inputs_for_bias_test(
        m, n, k)
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.5

    # Request the unbiased GEMM in fp32 and add the bias in fp32 so the
    # reference rounds to bf16 exactly once, like the fused epilogue does.
    # A bf16 out_no_bias would round twice, and since 1 bf16 ULP is 2.0 once
    # |out| reaches ~256, cancellation against the bias promotes that discarded
    # remainder into a multi-ULP error that the fused (single-rounded) result
    # does not have.
    out_no_bias = torch.ops.trtllm.nvfp4_gemm(act_fp4,
                                              w_fp4,
                                              act_sf,
                                              w_sf,
                                              alpha,
                                              torch.float32,
                                              allowed_backends=backend)
    ref = (out_no_bias + bias.float()).to(torch.bfloat16)

    out_fused = torch.ops.trtllm.nvfp4_gemm(act_fp4,
                                            w_fp4,
                                            act_sf,
                                            w_sf,
                                            alpha,
                                            torch.bfloat16,
                                            allowed_backends=backend,
                                            bias=bias)

    # Tolerance is kept because the biased and unbiased calls may pick
    # different autotuner tactics, i.e. a different accumulation order.
    torch.testing.assert_close(out_fused, ref, rtol=1e-2, atol=5e-3)


@pytest.mark.skipif(
    get_sm_version() < 100,
    reason="CUDA Core backend requires SM >= 100 (Blackwell or newer)",
)
@pytest.mark.parametrize("tuning", [False, True])
def test_nvfp4_gemm_cuda_core_rejects_m_above_limit(tuning):
    """Forcing cuda_core with M above the kernel limit raises ValueError.

    M=17 starts a separate tuning bucket and exceeds the CUDA Core limit.
    M=16 acceptance is covered by test_fp4_linear_cuda_core.
    """
    m = CudaCoreNVFP4Runner.MAX_M_DIMENSION + 1
    inputs = _make_nvfp4_inputs_for_bias_test(m, 1024, 1024)
    with torch.inference_mode(), autotune(tuning):
        with pytest.raises(ValueError,
                           match=f"M <= {CudaCoreNVFP4Runner.MAX_M_DIMENSION}"):
            torch.ops.trtllm.nvfp4_gemm(*inputs,
                                        torch.bfloat16,
                                        allowed_backends="cuda_core")


@pytest.mark.skipif(
    get_sm_version() < 100,
    reason="CUDA Core backend requires SM >= 100 (Blackwell or newer)",
)
@pytest.mark.parametrize("m", [17, 31])
def test_nvfp4_gemm_cuda_core_tactic_falls_back_above_limit(m):
    """An explicitly supplied cuda_core tactic falls back for M > 16."""
    inputs = list(_make_nvfp4_inputs_for_bias_test(m, 1024, 1024))
    runner = NVFP4GemmUnifiedRunner(0, torch.bfloat16, ["cutlass", "cuda_core"])
    with torch.inference_mode():
        output = runner(inputs=inputs, tactic=("cuda_core", 0))
        output_ref = torch.ops.trtllm.nvfp4_gemm(*inputs,
                                                 torch.bfloat16,
                                                 allowed_backends="cutlass")
    torch.cuda.synchronize()
    torch.testing.assert_close(output, output_ref, rtol=1e-2, atol=0.15)


@pytest.mark.skipif(
    get_sm_version() < 100,
    reason="CUDA Core backend requires SM >= 100 (Blackwell or newer)",
)
def test_nvfp4_gemm_cuda_core_fallback_skips_unavailable_backend(monkeypatch):
    """Without cutlass, M > 16 falls back to the first backend that can run.

    CuteDSL is made unavailable (as on SM120/121), so it must be skipped in
    favor of the later cuBLASLt entry instead of raising.
    """
    from tensorrt_llm._torch.cublaslt_utils import IS_CUBLASLT_AVAILABLE
    if not IS_CUBLASLT_AVAILABLE:
        pytest.skip("cuBLASLt is not available")

    def no_cutedsl(self, *, required=False):
        if required:
            raise ValueError("CuteDSL backend is not available.")
        return None

    monkeypatch.setattr(NVFP4GemmUnifiedRunner, "_get_cutedsl_runner",
                        no_cutedsl)
    # Keep the choice made with CuteDSL disabled out of the shared cache.
    monkeypatch.setattr(NVFP4GemmUnifiedRunner, "_cuda_core_fallback_cache", {})
    m = CudaCoreNVFP4Runner.MAX_M_DIMENSION + 1
    inputs = list(_make_nvfp4_inputs_for_bias_test(m, 1024, 1024))
    runner = NVFP4GemmUnifiedRunner(0, torch.bfloat16,
                                    ["cuda_core", "cutedsl", "cublaslt"])
    with torch.inference_mode():
        output = runner(inputs=inputs, tactic=("cuda_core", 0))
        output_ref = torch.ops.trtllm.nvfp4_gemm(*inputs,
                                                 torch.bfloat16,
                                                 allowed_backends="cublaslt")
    torch.cuda.synchronize()
    torch.testing.assert_close(output, output_ref, rtol=1e-2, atol=0.15)
    assert list(NVFP4GemmUnifiedRunner._cuda_core_fallback_cache.values()) == [
        "cublaslt"
    ]


def test_nvfp4_gemm_tuning_buckets_split_above_cuda_core_limit():
    """M just above the CUDA-core limit is tuned in its own bucket.

    Otherwise the power-of-2 bucket at the limit also serves those M values,
    and a cuda_core tactic tuned there would leave them untuned.
    """
    limit = CudaCoreNVFP4Runner.MAX_M_DIMENSION
    assert _map_nvfp4_gemm_tuning_bucket(limit) == limit
    assert _map_nvfp4_gemm_tuning_bucket(limit + 1) == limit + 1
    assert _map_nvfp4_gemm_tuning_bucket(2 * limit - 1) == limit + 1
    assert _map_nvfp4_gemm_tuning_bucket(2 * limit) == 2 * limit
    assert _map_nvfp4_gemm_tuning_bucket(limit // 2 + 1) == limit // 2
    assert limit + 1 in _nvfp4_gemm_tuning_buckets(8 * limit)
    assert limit + 1 in _nvfp4_gemm_tuning_buckets(limit + 1)
    assert limit + 1 not in _nvfp4_gemm_tuning_buckets(limit)
    # Every bucket maps to itself, so tuned profiles are found at runtime.
    for bucket in _nvfp4_gemm_tuning_buckets(8 * limit):
        assert _map_nvfp4_gemm_tuning_bucket(bucket) == bucket


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE
                    or get_sm_version() not in (100, 103, 107),
                    reason="Requires SM100/SM103/SM107 CuTe DSL")
@pytest.mark.parametrize("m", [1, 128])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nvfp4_gemm_cutedsl(m, with_bias, monkeypatch, tmp_path):
    from tensorrt_llm._torch.autotuner import OptimizationProfile
    from tensorrt_llm._torch.custom_ops import (cute_dsl_custom_ops,
                                                torch_custom_ops)

    sm_version = get_sm_version()
    if sm_version == 107 and not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.skip("Requires Rubin CuTe DSL helpers")
    torch.manual_seed(19999)
    dtype = torch.bfloat16
    x = torch.randn(m, 128, dtype=dtype, device="cuda")
    w = torch.randn(256, 128, dtype=dtype, device="cuda")
    x_scale = 2688 / x.abs().max().float()
    w_scale = 2688 / w.abs().max().float()
    x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_scale, 16, False)
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_scale, 16, False)
    # Match Linear.alpha's [1] shape: compiled CuTe DSL kernels are cached per
    # process, and a 0-d alpha cannot reuse a kernel compiled for [1].
    alpha = (1 / (x_scale * w_scale)).reshape(1)
    inputs = [x_fp4, w_fp4, x_sf, w_sf, alpha]
    bias = torch.randn(256, dtype=dtype, device="cuda") if with_bias else None
    reference = torch.ops.trtllm.nvfp4_gemm_cutlass(*inputs, dtype)

    tuner = isolate_autotuner_cache(monkeypatch)
    monkeypatch.setattr(tuner, "warmup", 1)
    monkeypatch.setattr(tuner, "repeat", 1)
    monkeypatch.setattr(tuner, "stream_delay_micro_secs", 10)
    op = torch.ops.trtllm.nvfp4_gemm
    kwargs = {"allowed_backends": "cutedsl", "bias": bias}
    with torch.inference_mode():
        # Exercise the uncached fallback through the public dispatcher.
        fallback_no_bias = op(*inputs, dtype, allowed_backends="cutedsl")
        torch.testing.assert_close(fallback_no_bias,
                                   reference,
                                   rtol=1e-2,
                                   atol=0.15)
        fallback = op(*inputs, dtype, **kwargs)
        expected = (fallback_no_bias +
                    bias if bias is not None else fallback_no_bias)
        torch.testing.assert_close(fallback, expected, rtol=0, atol=0)
        runner = torch_custom_ops.NVFP4GemmUnifiedRunner(0, dtype, ["cutedsl"])
        tactics = runner.get_valid_tactics(inputs, OptimizationProfile())
        assert tactics and all(backend == "cutedsl" for backend, _ in tactics)
        runner_type = (cute_dsl_custom_ops.CuteDSLNVFP4RubinLinear
                       if sm_version == 107 else
                       cute_dsl_custom_ops.CuteDSLNVFP4BlackwellRunner)
        # Profile one real tactic to keep the dispatcher regression fast.
        monkeypatch.setattr(runner_type, "get_valid_tactics",
                            lambda self, inputs, profile: [tactics[0][1]])
        with autotune(cache_path=str(tmp_path / "nvfp4_dispatch.json"),
                      skip_dynamic_tuning_buckets=True):
            tuned = op(*inputs, dtype, **kwargs)
        op_name = "trtllm::nvfp4_gemm::gemm"
        assert tuner.stats.tuned_op_profiled_configs.get(op_name, 0) > 0
        assert not tuner.stats.failed_profiling_count.get(op_name, set())
        cached = op(*inputs, dtype, **kwargs)
        cached_no_bias = op(*inputs, dtype, allowed_backends="cutedsl")
        torch.testing.assert_close(cached_no_bias,
                                   reference,
                                   rtol=1e-2,
                                   atol=0.15)
        expected = (cached_no_bias +
                    bias if bias is not None else cached_no_bias)
        for result in (tuned, cached):
            assert result.shape == (m, 256)
            assert result.dtype == dtype
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = op(*inputs, dtype, **kwargs)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, cached, rtol=0, atol=0)


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE
                    or get_sm_version() not in (100, 103),
                    reason="Requires SM100/SM103 CuTe DSL")
@pytest.mark.parametrize("m", [64, 256])
@pytest.mark.parametrize("split_k", [2, 4, 8])
def test_nvfp4_gemm_cutedsl_split_k(m, split_k):
    """The full sweep splits long K for small N with and without swapping A
    and B, and every split launch computes the product, also on graph replay."""
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    torch.manual_seed(0)
    dtype = torch.bfloat16
    n, k = 512, 7168
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    w = torch.randn(n, k, dtype=dtype, device="cuda")
    x_scale = 2688 / x.abs().max().float()
    w_scale = 2688 / w.abs().max().float()
    x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_scale, 16, False)
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_scale, 16, False)
    alpha = (1 / (x_scale * w_scale)).reshape(1)
    inputs = [x_fp4, w_fp4, x_sf, w_sf, alpha]
    reference = torch.ops.trtllm.nvfp4_gemm_cutlass(*inputs, dtype)

    runner = cute_dsl_custom_ops.CuteDSLNVFP4BlackwellRunner(dtype)
    swap_ab = m <= 128
    tactic = ((128, 128), (1, 1), swap_ab, False, 1, True, split_k)
    assert tactic in runner.get_valid_tactics(inputs, None)
    with torch.inference_mode():
        assert calc_diff(runner(inputs, tactic=tactic), reference) < 1e-4
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = runner(inputs, tactic=tactic)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert calc_diff(output, reference) < 1e-4


def _skip_if_no_locality_domain():
    if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.skip("CuTe DSL package with Rubin support is not available")
    is_locality_domain_enabled.cache_clear()
    if not is_locality_domain_enabled():
        pytest.skip(
            "locality domain localization is not enabled/supported on this system"
        )


def _create_fp4_weights(output_size, hidden_size, dtype):
    weight = torch.randn((output_size, hidden_size), dtype=dtype).cuda()
    weight_sf_global = (448 * 6) / weight.abs().max().float()
    weight_fp4, weight_sf_block = torch.ops.trtllm.fp4_quantize(
        weight, weight_sf_global, scaling_vector_size, False)
    weight_sf_block_unswizzled = (
        torch.ops.trtllm.block_scale_interleave_reverse(
            weight_sf_block.cpu().view(pad_up(output_size, 128), -1)))
    return weight_fp4, weight_sf_block, weight_sf_block_unswizzled, weight_sf_global


def _create_fp4_input(seq_len, hidden_size, dtype):
    input_raw = torch.randn(seq_len, hidden_size, dtype=dtype).cuda()
    input_sf_global = (448 * 6) / input_raw.abs().max().float()
    input_fp4, input_sf_block = torch.ops.trtllm.fp4_quantize(
        input_raw, input_sf_global, scaling_vector_size, False)
    return Fp4QuantizedTensor(input_fp4, input_sf_block), input_sf_global


def _make_locality_domain_weight_dict(weight_fp4,
                                      weight_sf_block_unswizzled,
                                      input_sf_global,
                                      weight_sf_global,
                                      bias=None):
    weight_dict = {
        "input_scale": 1.0 / input_sf_global.cpu(),
        "weight": weight_fp4.cpu(),
        "weight_scale": weight_sf_block_unswizzled.view(torch.float8_e4m3fn),
        "weight_scale_2": 1.0 / weight_sf_global.cpu(),
    }
    if bias is not None:
        weight_dict["bias"] = bias
    return [weight_dict]


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize(
    "mnk",
    [(1, 7168, 2112), (256, 7168, 2112)],
)
def test_fp4_linear_locality_domain_correctness(mnk, monkeypatch, tmp_path):
    _skip_if_no_locality_domain()
    from tensorrt_llm._torch.autotuner import OptimizationProfile

    torch.manual_seed(0)
    seq_len, output_size, hidden_size = mnk
    dtype = torch.bfloat16
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)

    locality_domain_linear = Linear(
        in_features=hidden_size,
        out_features=output_size,
        bias=False,
        dtype=dtype,
        quant_config=quant_config,
        nvfp4_allowed_backends=["cutedsl"],
        locality_domain_policy=LocalityDomainPolicy(enabled=True))
    assert locality_domain_linear.partition_plan.enabled

    weight_fp4, weight_sf, weight_sf_unswizzled, weight_sf_global = (
        _create_fp4_weights(output_size, hidden_size, dtype))
    input_tensor, input_sf_global = _create_fp4_input(seq_len, hidden_size,
                                                      dtype)
    weight_dict = _make_locality_domain_weight_dict(weight_fp4,
                                                    weight_sf_unswizzled,
                                                    input_sf_global,
                                                    weight_sf_global)

    locality_domain_linear.load_weights(weight_dict)
    locality_domain_linear = locality_domain_linear.cuda()
    locality_domain_linear.post_load_weights()

    tuner = isolate_autotuner_cache(monkeypatch)
    # Compile each tactic before the autotuner captures its CUDA graph.
    monkeypatch.setattr(tuner, "warmup", 1)
    monkeypatch.setattr(tuner, "repeat", 1)
    monkeypatch.setattr(tuner, "stream_delay_micro_secs", 10)
    with torch.inference_mode():
        output_base = torch.ops.trtllm.nvfp4_gemm_cutlass(
            input_tensor.fp4_tensor,
            weight_fp4,
            input_tensor.scaling_factor,
            weight_sf,
            1.0 / (input_sf_global * weight_sf_global),
            dtype,
        )

    with torch.inference_mode(), autotune(cache_path=str(
            tmp_path / "locality_domain.json"),
                                          skip_dynamic_tuning_buckets=True):
        output_tuned = locality_domain_linear.forward(input_tensor)

    torch.cuda.synchronize()
    torch.testing.assert_close(output_base, output_tuned, rtol=1e-2, atol=0.15)

    assert seq_len in (1, 256), (
        f"tactic expectations are only defined for seq_len 1 and 256, got {seq_len}"
    )
    op_name = ("trtllm::cute_dsl_nvfp4_gemm_locality_domain_inplace_rubin"
               "::locality_domain_concurrent")
    assert tuner.stats.tuned_op_profiled_configs.get(op_name,
                                                     0) > 0, str(tuner.stats)
    assert not tuner.stats.failed_profiling_count.get(op_name, set())

    with tuner.capture() as tactics_capture, torch.inference_mode():
        output_locality_domain = locality_domain_linear.forward(
            input_tensor).clone()

    torch.cuda.synchronize()
    assert locality_domain_linear.partition_plan.num_partitions == 2
    torch.testing.assert_close(output_base,
                               output_locality_domain,
                               rtol=1e-2,
                               atol=0.15)

    assert len(tactics_capture._captured_contexts) == 1
    context = tactics_capture._captured_contexts[0]
    assert context["custom_op"] == op_name
    concurrent_runner = context["runners"][0]
    tactics = concurrent_runner.get_valid_tactics(context["inputs"],
                                                  OptimizationProfile())
    base_tactics = [tactic for tactic in tactics if tactic[0] == "base"]
    mixed_tactics = [
        tactic for tactic in tactics if tactic[0] == "mixed_clusters"
    ]

    if seq_len == 1:
        assert {tactic[4] for tactic in base_tactics} == {True}
        assert not mixed_tactics
        replay_tactics = [base_tactics[0]]
    else:
        assert {tactic[4] for tactic in base_tactics} == {False}
        assert {tactic[5] for tactic in mixed_tactics} == {True}
        replay_tactics = [base_tactics[0], mixed_tactics[0]]

    for tactic in replay_tactics:
        with torch.inference_mode():
            context["inputs"][-1].zero_()
            concurrent_runner(context["inputs"], tactic=tactic)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            output_base,
            context["inputs"][-1][:, :output_size],
            rtol=1e-2,
            atol=0.15,
        )


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("input_kind", ["quantized-tensor", "tuple"])
def test_fp4_linear_locality_domain_rank3_prequantized_input(
        input_kind, monkeypatch):
    _skip_if_no_locality_domain()
    torch.manual_seed(0)

    batch_size, seq_len = 2, 3
    output_size, hidden_size = 192, 128
    dtype = torch.bfloat16
    common_kwargs = {
        "in_features": hidden_size,
        "out_features": output_size,
        "bias": False,
        "dtype": dtype,
        "quant_config": QuantConfig(quant_algo=QuantAlgo.NVFP4),
        "nvfp4_allowed_backends": ["cutlass"],
    }
    base_linear = Linear(**common_kwargs,
                         locality_domain_policy=LocalityDomainPolicy(
                             enabled=False))
    locality_domain_linear = Linear(**common_kwargs,
                                    locality_domain_policy=LocalityDomainPolicy(
                                        enabled=True))

    input_flat, input_sf_global = _create_fp4_input(batch_size * seq_len,
                                                    hidden_size, dtype)
    reference_input = Fp4QuantizedTensor(
        input_flat.fp4_tensor.reshape(batch_size, seq_len,
                                      input_flat.fp4_tensor.shape[-1]),
        input_flat.scaling_factor,
        input_flat.is_sf_swizzled,
    )
    input_tensor = (reference_input if input_kind == "quantized-tensor" else
                    (reference_input.fp4_tensor,
                     reference_input.scaling_factor))
    weight_fp4, _, weight_sf_unswizzled, weight_sf_global = (
        _create_fp4_weights(output_size, hidden_size, dtype))
    weight_dict = _make_locality_domain_weight_dict(
        weight_fp4,
        weight_sf_unswizzled,
        input_sf_global,
        weight_sf_global,
    )
    base_linear.load_weights(weight_dict)
    base_linear = base_linear.cuda()
    base_linear.post_load_weights()
    locality_domain_linear.load_weights(weight_dict)
    locality_domain_linear = locality_domain_linear.cuda()
    locality_domain_linear.post_load_weights()
    assert locality_domain_linear.partition_plan.enabled

    isolate_autotuner_cache(monkeypatch)
    with torch.inference_mode(), autotune(skip_dynamic_tuning_buckets=True):
        output_base = base_linear(reference_input)
        output_locality_domain = locality_domain_linear(input_tensor)

    assert output_locality_domain.shape == (batch_size, seq_len, output_size)
    torch.testing.assert_close(output_locality_domain,
                               output_base,
                               rtol=1e-2,
                               atol=0.15)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
def test_fp4_fused_gate_up_linear_locality_domain_correctness(monkeypatch):
    _skip_if_no_locality_domain()
    torch.manual_seed(0)

    m, intermediate_size, hidden_size = 1, 1024, 2048
    output_size = 2 * intermediate_size
    dtype = torch.bfloat16
    weights_loading_config = WeightsLoadingConfig(
        weight_mode=WeightMode.FUSED_GATE_UP_LINEAR)
    locality_domain_linear = Linear(
        in_features=hidden_size,
        out_features=output_size,
        bias=False,
        dtype=dtype,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        weights_loading_config=weights_loading_config,
        fused_weight_shard_indices_mapping={
            "gate": (0, intermediate_size),
            "up": (intermediate_size, intermediate_size),
        },
        use_cute_dsl_blockscaling_mm=True,
        nvfp4_allowed_backends=["cutlass"],
        locality_domain_policy=LocalityDomainPolicy(enabled=True),
    )
    assert locality_domain_linear.partition_plan.enabled

    input_tensor, input_sf_global = _create_fp4_input(m, hidden_size, dtype)
    full_weight = torch.randn(output_size,
                              hidden_size,
                              dtype=dtype,
                              device="cuda")
    weight_sf_global = (448 * 6) / full_weight.abs().max().float()
    weight_dicts = []
    quantized_weights = []
    quantized_weight_scales = []
    for weight in full_weight.chunk(2, dim=0):
        weight_fp4, weight_sf = torch.ops.trtllm.fp4_quantize(
            weight, weight_sf_global, scaling_vector_size, False)
        weight_sf_unswizzled = (torch.ops.trtllm.block_scale_interleave_reverse(
            weight_sf.cpu().view(pad_up(intermediate_size, 128), -1)))
        quantized_weights.append(weight_fp4)
        quantized_weight_scales.append(weight_sf)
        weight_dicts.append(
            _make_locality_domain_weight_dict(
                weight_fp4,
                weight_sf_unswizzled,
                input_sf_global,
                weight_sf_global,
            )[0])

    locality_domain_linear.load_weights(weight_dicts)
    for attr in (
            "tmp_nvfp4_weight_scales",
            "tmp_nvfp4_input_scales_list",
            "tmp_nvfp4_weight_scale_2_list",
            "tmp_nvfp4_pre_quant_scale",
    ):
        assert not hasattr(locality_domain_linear, attr)
    locality_domain_linear = locality_domain_linear.cuda()
    locality_domain_linear.post_load_weights()

    shards = locality_domain_linear._locality_domain_weight_shards
    assert shards is not None
    for shard, weight, weight_scale in zip(shards, quantized_weights,
                                           quantized_weight_scales):
        assert torch.equal(shard["weight"], weight)
        assert torch.equal(shard["weight_scale"], weight_scale)
    assert locality_domain_linear.weight.numel() == 0
    assert locality_domain_linear.weight_scale.numel() == 0

    isolate_autotuner_cache(monkeypatch)
    with torch.inference_mode(), autotune(skip_dynamic_tuning_buckets=True):
        alpha = 1.0 / (input_sf_global * weight_sf_global)
        base_gate_up = torch.cat([
            torch.ops.trtllm.nvfp4_gemm_cutlass(
                input_tensor.fp4_tensor,
                weight,
                input_tensor.scaling_factor,
                weight_scale,
                alpha,
                dtype,
            ) for weight, weight_scale in zip(quantized_weights,
                                              quantized_weight_scales)
        ],
                                 dim=-1)
        locality_domain_gate_up = locality_domain_linear(input_tensor)
        base_activated = swiglu(base_gate_up)
        locality_domain_activated = swiglu(locality_domain_gate_up)

    torch.cuda.synchronize()
    torch.testing.assert_close(locality_domain_gate_up,
                               base_gate_up,
                               rtol=1e-2,
                               atol=0.15)
    torch.testing.assert_close(locality_domain_activated,
                               base_activated,
                               rtol=3e-2,
                               atol=2.0)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize(
    ("output_size", "hidden_size"),
    [
        pytest.param(7168, 2112, id="aligned-production-shape"),
        pytest.param(192, 128, id="padded-scale-reload"),
    ],
)
def test_fp4_linear_locality_domain_weight_lifecycle_and_global_bias(
        output_size, hidden_size):
    _skip_if_no_locality_domain()
    torch.manual_seed(0)

    m = 8
    dtype = torch.bfloat16
    linear = Linear(
        in_features=hidden_size,
        out_features=output_size,
        bias=True,
        dtype=dtype,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        nvfp4_allowed_backends=["cutedsl"],
        locality_domain_policy=LocalityDomainPolicy(enabled=True),
    )
    assert linear.partition_plan.enabled

    input_tensor, input_sf_global = _create_fp4_input(m, hidden_size, dtype)

    def make_weight_generation():
        weight_fp4, weight_sf, weight_sf_unswizzled, weight_sf_global = (
            _create_fp4_weights(output_size, hidden_size, dtype))
        bias = torch.randn(output_size, dtype=dtype)
        weight_dict = _make_locality_domain_weight_dict(
            weight_fp4,
            weight_sf_unswizzled,
            input_sf_global,
            weight_sf_global,
            bias,
        )
        return (weight_fp4, weight_sf, weight_sf_unswizzled, weight_sf_global,
                bias, weight_dict)

    def check_output(weight_fp4, weight_sf, weight_sf_global):
        with torch.inference_mode():
            output_no_bias = linear.apply_linear(input_tensor, None)
            output = linear(input_tensor)
            reference = torch.ops.trtllm.nvfp4_gemm_cutlass(
                input_tensor.fp4_tensor,
                weight_fp4,
                input_tensor.scaling_factor,
                weight_sf,
                1.0 / (input_sf_global * weight_sf_global),
                dtype,
            )
        torch.testing.assert_close(output_no_bias,
                                   reference,
                                   rtol=1e-2,
                                   atol=0.15)
        torch.testing.assert_close(output,
                                   output_no_bias + linear.bias,
                                   rtol=1e-2,
                                   atol=0.15)

    first_generation = make_weight_generation()
    first_weight, first_scale, _, first_scale_global, first_bias, weight_dict = (
        first_generation)
    linear.load_weights(weight_dict)
    linear = linear.cuda()
    full_weight = linear.weight.data.clone()
    full_bias = linear.bias.data.clone()
    linear.post_load_weights()
    shards = linear._locality_domain_weight_shards
    assert shards is not None
    assert len(shards) == linear.partition_plan.num_partitions

    layout = linear.partition_plan.layout
    assert layout is not None
    assert layout.padded_axis_extent == full_weight.size(0)
    partition_n = layout.per_partition_axis_extent(padded=True)
    for shard in shards:
        assert shard["weight"].shape == (partition_n, full_weight.shape[1])

    reconstructed = torch.cat([shard["weight"] for shard in shards], dim=0)
    assert torch.equal(reconstructed.cpu(), full_weight.cpu())
    assert linear.weight.numel() == 0
    assert linear.weight_scale.numel() == 0
    assert torch.equal(linear.bias.cpu(), full_bias.cpu())
    torch.testing.assert_close(full_bias.cpu(), first_bias)
    assert all(set(shard) == {"weight", "weight_scale"} for shard in shards)
    assert all("param" not in metadata
               for metadata in linear.rebuild_tensor_metadata.values())
    check_output(first_weight, first_scale, first_scale_global)

    original_weight_shape = (output_size, hidden_size // 2)
    original_scale_shape = tuple(
        linear.rebuild_tensor_metadata["weight_scale"]["meta"].shape)
    linear.pre_reload_weights()
    assert linear._locality_domain_weight_shards is None
    assert tuple(linear.weight.shape) == original_weight_shape
    assert tuple(linear.weight_scale.shape) == original_scale_shape
    assert linear.rebuild_tensor_metadata == {}

    second_generation = make_weight_generation()
    (second_weight, second_scale, second_scale_unswizzled, second_scale_global,
     second_bias, second_weight_dict) = second_generation
    linear.load_weights(second_weight_dict)
    linear.post_load_weights()
    second_shards = linear._locality_domain_weight_shards
    assert second_shards is not None
    assert second_shards is not shards
    assert torch.equal(
        torch.cat([shard["weight"] for shard in second_shards], dim=0),
        second_weight,
    )

    logical_scale_parts = []
    shard_n = output_size // len(second_shards)
    for shard in second_shards:
        padded_rows = pad_up(shard_n, 128)
        scale = shard["weight_scale"].view(padded_rows, -1)
        scale = torch.ops.trtllm.block_scale_interleave_reverse(scale)
        logical_scale_parts.append(scale[:shard_n])
    reloaded_scale = torch.cat(logical_scale_parts, dim=0)
    torch.testing.assert_close(reloaded_scale.cpu(),
                               second_scale_unswizzled[:output_size])
    assert linear.weight.numel() == 0
    assert linear.weight_scale.numel() == 0
    assert all("bias" not in shard for shard in second_shards)
    torch.testing.assert_close(linear.bias.cpu(), second_bias)
    check_output(second_weight, second_scale, second_scale_global)
