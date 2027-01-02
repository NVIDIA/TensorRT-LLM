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
import os
import subprocess
import sys
from typing import Any, Optional, Tuple
from unittest import mock

import pytest
import torch
from _torch.helpers import (assert_autotuned, assert_autotuner_cache_hit,
                            calc_diff, isolate_autotuner_cache,
                            per_block_cast_to_fp8, per_block_cast_to_fp8_e8m0)
from utils.util import (getSMVersion, isSM100Family, isSM120Family,
                        stage_headerless_trtllm_package)

import tensorrt_llm.quantization.utils.fp8_utils as fp8_utils
from tensorrt_llm._torch.autotuner import AutoTuner, NvMMHConfig, autotune
from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops
from tensorrt_llm._torch.cute_dsl_utils import (IS_CUTLASS_DSL_AVAILABLE,
                                                IS_CUTLASS_DSL_RUBIN_AVAILABLE)

_SKIP_NOT_SM100_CUTE_DSL = pytest.mark.skipif(
    getSMVersion() not in (100, 103) or not IS_CUTLASS_DSL_AVAILABLE,
    reason="The test requires CuTe DSL on SM100/SM103. Current SM is %d." %
    getSMVersion(),
)
_SKIP_NOT_SM107_CUTE_DSL = pytest.mark.skipif(
    getSMVersion() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The test requires SM107 and SM107 CuTe DSL support.",
)

# Representative (k, n) shapes covering partial N scale blocks (n % 128 != 0),
# short-K wide-N, long-K multi-stage pipelines, and a small square matrix.
_GEMM_SHAPES = [(7168, 2112), (512, 32768), (16384, 7168), (1024, 1024)]
_GEMM_MS = [7, 128, 4096]
_BMM_SHAPES = [(7168, 2112), (512, 32768), (16384, 7168)]
_BMM_MS = [7, 128]
_BMM_GROUPS = [4, 16]


def _make_bf16_gemm_inputs(
    m: int,
    n: int,
    k: int,
    *,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BF16 operands scaled so ``a @ b.T`` has O(1) variance and neither
    operand hits the 1e-4 quantization amax floor."""
    torch.random.manual_seed(seed)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / (k**0.5)
    return a, b


def _make_fp8_bmm_inputs(
    num_groups: int,
    m: int,
    n: int,
    k: int,
    *,
    seed: int = 0,
    a_magnitudes: Optional[torch.Tensor] = None,
    b_magnitudes: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor]:
    torch.random.manual_seed(seed)
    a_fp32 = torch.randn((m, num_groups, k), device="cuda")
    if a_magnitudes is not None:
        a_fp32 = a_fp32 * a_magnitudes
    a = a_fp32.to(torch.bfloat16)

    b_fp32 = torch.randn((num_groups, n, k), device="cuda")
    if b_magnitudes is not None:
        b_fp32 = b_fp32 * b_magnitudes
    else:
        b_fp32 = b_fp32 / (k**0.5)
    b = b_fp32.to(torch.bfloat16)

    a_fp8, a_scales = torch.ops.trtllm.fp8_batched_quantize_1x128_permute102(a)
    b_fp8 = torch.empty_like(b, dtype=torch.float8_e4m3fn)
    b_scales = torch.empty((num_groups, (n + 127) // 128, (k + 127) // 128),
                           device="cuda",
                           dtype=torch.float32)
    for group_idx in range(num_groups):
        b_fp8[group_idx], b_scales[group_idx] = per_block_cast_to_fp8(
            b[group_idx])
    return a, b, a_fp8, a_scales, b_fp8, b_scales


def _make_rubin_mxfp8_k128_inputs(
    m: int,
    n: int,
    k: int,
    *,
    seed: int = 0,
    b_scale: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor]:
    torch.random.manual_seed(seed)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * b_scale
    a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(a)
    b_fp8, b_sf_k128 = per_block_cast_to_fp8_e8m0(b)
    b_sf = fp8_utils.transform_k128_scales_to_cutedsl_mxfp8_layout(b_sf_k128,
                                                                   mn=n,
                                                                   k=k)
    alpha = torch.ones((), dtype=torch.float32, device="cuda")
    return a, b, a_fp8, b_fp8, a_sf, b_sf, alpha


def _assert_fp8_close(output: torch.Tensor,
                      expected: torch.Tensor,
                      *,
                      max_diff: float = 1e-3,
                      msg: Any = None) -> None:
    assert torch.isfinite(output).all(), msg
    assert calc_diff(output, expected) < max_diff, msg

    # Per-128x128-tile calc_diff catches localized tile corruption that a
    # global metric over large outputs would dilute.
    tile = 128
    m, n = output.shape[-2], output.shape[-1]
    if m > tile or n > tile or output.ndim > 2:
        pad_m = (-m) % tile
        pad_n = (-n) % tile
        x = output.float()
        y = expected.float()
        if pad_m or pad_n:
            x = torch.nn.functional.pad(x, (0, pad_n, 0, pad_m))
            y = torch.nn.functional.pad(y, (0, pad_n, 0, pad_m))
        batch_shape = x.shape[:-2]
        x = x.reshape(*batch_shape, x.shape[-2] // tile, tile,
                      x.shape[-1] // tile, tile)
        y = y.reshape(*batch_shape, y.shape[-2] // tile, tile,
                      y.shape[-1] // tile, tile)
        reduce_dims = (-3, -1)
        denominator = (x.square().sum(dim=reduce_dims, dtype=torch.float64) +
                       y.square().sum(dim=reduce_dims, dtype=torch.float64))
        numerator = 2.0 * (x * y).sum(dim=reduce_dims, dtype=torch.float64)
        tile_diff = torch.where(denominator > 0,
                                1.0 - numerator / denominator.clamp(min=1e-30),
                                0.0)
        tile_max_diff = max(5e-3, 2.0 * max_diff)
        max_tile = tile_diff.max().item()
        assert max_tile < tile_max_diff, (
            f"{msg}: max 128x128 tile calc_diff {max_tile:.3e} >= "
            f"{tile_max_diff:.3e}")


def _cap_valid_tactics(monkeypatch: pytest.MonkeyPatch,
                       runner_cls: type,
                       max_tactics: int = 2) -> None:
    """Limit a runner's valid tactics to keep autotune wiring tests fast while
    still executing real tactic generation and multi-tactic profiling."""
    orig = runner_cls.get_valid_tactics

    def capped(self, inputs, profile, **kwargs):
        tactics = orig(self, inputs, profile, **kwargs)
        assert tactics
        return tactics[:max_tactics]

    monkeypatch.setattr(runner_cls, "get_valid_tactics", capped)


def _dequantize_1x128(x_fp8: torch.Tensor,
                      scales: torch.Tensor) -> torch.Tensor:
    """FP64 values of rows quantized per 1x128 block, where
    scales[..., j, i] scales K block j of row i."""
    m = x_fp8.shape[-2]
    return x_fp8.double() * scales[..., :m].transpose(
        -1, -2).double().repeat_interleave(128, -1)


def _dequantize_128x128(x_fp8: torch.Tensor,
                        scales: torch.Tensor) -> torch.Tensor:
    n, k = x_fp8.shape[-2], x_fp8.shape[-1]
    expanded = scales.double().repeat_interleave(
        128, -2)[..., :n, :].repeat_interleave(128, -1)[..., :, :k]
    return x_fp8.double() * expanded


def _k_block_magnitudes(k: int) -> torch.Tensor:
    """Per-128-column magnitudes, so a K slice that applied the block scales
    of another slice would not compute the product."""
    exponents = torch.randint(-3, 4, (k // 128, ), device="cuda")
    return torch.exp2(exponents.float()).repeat_interleave(128)


def _n_block_magnitudes(n: int, k: int) -> torch.Tensor:
    """Per-128x128-block magnitudes of B that differ between the N blocks of
    every K block, so a tile that applied the scale of another N block would
    not compute the product."""
    n_blocks = torch.arange((n + 127) // 128, device="cuda")[:, None]
    k_blocks = torch.arange((k + 127) // 128, device="cuda")[None, :]
    magnitudes = torch.exp2(((n_blocks + 2 * k_blocks) % 5).float())
    return magnitudes.repeat_interleave(128, 0)[:n].repeat_interleave(128,
                                                                      1)[:, :k]


def _sm100_fp8_tile_shape_tactics(runner, inputs):
    """Full-sweep 1-CTA and 2-CTA tactics, with and without a cluster along
    N, of every MMA tile."""
    clusters = {False: ((1, 1), (1, 2)), True: ((2, 1), (2, 2))}
    tactics = [
        tactic for tactic in runner.get_valid_tactics(inputs, None)
        if tactic[2] in clusters[tactic[0]]
    ]
    assert {tactic[1][1] for tactic in tactics} == {32, 64, 128}
    return tactics


def _assert_matches_dequantized(output, expected, tactic):
    assert torch.isfinite(output).all(), tactic
    torch.testing.assert_close(output.double(),
                               expected,
                               rtol=1e-2,
                               atol=1e-3 * expected.abs().amax().item(),
                               msg=lambda msg: f"{tactic}: {msg}")
    assert calc_diff(output, expected) < 1e-5, tactic


@pytest.mark.skipif(
    getSMVersion() not in (100, 103, 107) or not IS_CUTLASS_DSL_AVAILABLE,
    reason="The small-M kernel needs CuTe DSL on SM100/SM103/SM107",
)
@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("k, n", [(5120, 2304), (1152, 5120)])
def test_fp8_block_scale_small_m_matches_reference(m, k, n, monkeypatch):
    """The small-M tactic equals the dequantized product; the race may pick either path."""
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
        FP8BlockScaleGemmRunner, fp8_block_scale_gemm_autotuned)

    a, b = _make_bf16_gemm_inputs(m, n, k, seed=0)
    b_fp8, b_sf = per_block_cast_to_fp8_e8m0(b)
    reference = (a.double() @ _dequantize_128x128(b_fp8, b_sf).t()).float()
    packed = fp8_utils.transform_sf_into_required_layout(b_sf,
                                                         mn=n,
                                                         k=k,
                                                         recipe=(1, 128, 128),
                                                         is_sfa=False)

    runner = FP8BlockScaleGemmRunner(torch.bfloat16)
    inputs = [a, b_fp8, packed, b_sf]
    assert runner.small_m_applies(inputs)
    torch.testing.assert_close(runner(inputs, tactic=0).float(),
                               reference,
                               rtol=1e-2,
                               atol=1e-2)

    from tensorrt_llm._torch.custom_ops.torch_custom_ops import \
        _FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP

    tuner = isolate_autotuner_cache(monkeypatch)
    seen_ops = []
    orig_choose_one = tuner.choose_one

    def spy_choose_one(custom_op, *args, **kwargs):
        seen_ops.append(custom_op)
        return orig_choose_one(custom_op, *args, **kwargs)

    monkeypatch.setattr(tuner, "choose_one", spy_choose_one)
    with autotune(skip_dynamic_tuning_buckets=True):
        tuned = fp8_block_scale_gemm_autotuned(*inputs)
    assert _FP8_BLOCK_SCALE_GEMM_AUTOTUNED_OP in seen_ops, (
        f"Expected outer small-M race op in choose_one calls, got {seen_ops}")
    assert_autotuned(tuner)
    served = assert_autotuner_cache_hit(
        tuner, lambda: fp8_block_scale_gemm_autotuned(*inputs))
    torch.testing.assert_close(served, tuned, rtol=0, atol=0)
    _assert_fp8_close(served, reference, max_diff=1e-2)


@pytest.mark.skipif(
    not isSM100Family(),
    reason="The test is for Blackwell only. Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize(
    "m, k, n, run_autotune",
    [(m, k, n, False) for k, n in _GEMM_SHAPES for m in _GEMM_MS] +
    [pytest.param(7, 7168, 2112, True, id="autotune-7-7168-2112")],
)
def test_fp8_block_scale_deep_gemm(m, k, n, run_autotune, monkeypatch):
    a, b = _make_bf16_gemm_inputs(m, n, k, seed=0)
    act_b_fp8, act_b_sf = per_block_cast_to_fp8_e8m0(b)
    output_expected = a.float() @ b.float().t()

    if run_autotune:
        tuner = isolate_autotuner_cache(monkeypatch)
        with autotune(skip_dynamic_tuning_buckets=True):
            tuned = torch.ops.trtllm.fp8_swap_ab_gemm(a, act_b_fp8, act_b_sf)
        assert_autotuned(tuner)
        output = assert_autotuner_cache_hit(
            tuner,
            lambda: torch.ops.trtllm.fp8_swap_ab_gemm(a, act_b_fp8, act_b_sf),
        )
        torch.testing.assert_close(output, tuned, rtol=0, atol=0)
    else:
        output = torch.ops.trtllm.fp8_swap_ab_gemm(a, act_b_fp8, act_b_sf)

    _assert_fp8_close(output, output_expected, max_diff=1e-2)


@pytest.mark.skipif(
    getSMVersion() not in (100, 107, 89, 120, 121),
    reason="The test is for Blackwell and Ada only. Current SM is %d." %
    getSMVersion(),
)
@pytest.mark.parametrize("k, n", _GEMM_SHAPES)
@pytest.mark.parametrize("m", _GEMM_MS)
def test_fp8_block_scale_gemm(m, k, n):
    a, b = _make_bf16_gemm_inputs(m, n, k, seed=0)

    if isSM120Family():
        act_a_fp8, act_a_sf = fp8_utils.per_token_quant_and_transform(a)
        act_b_fp8, act_b_sf = per_block_cast_to_fp8_e8m0(b)
        act_b_sf = fp8_utils.transform_sf_into_required_layout(
            act_b_sf,
            mn=act_b_fp8.shape[0],
            k=act_b_fp8.shape[1],
            recipe=(1, 128, 128),
            is_sfa=False)
    else:
        act_a_fp8, act_a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
        act_b_fp8, act_b_sf = per_block_cast_to_fp8(b)

    output_expected = a.float() @ b.float().t()
    output = torch.ops.trtllm.fp8_block_scaling_gemm(act_a_fp8, act_b_fp8,
                                                     act_a_sf, act_b_sf)
    _assert_fp8_close(output, output_expected, max_diff=1e-3)


@_SKIP_NOT_SM100_CUTE_DSL
@pytest.mark.parametrize(
    "m, k, n, use_tvm_ffi, run_autotune",
    [(m, k, n, True, False) for k, n in _GEMM_SHAPES for m in _GEMM_MS] + [
        pytest.param(7, 1024, 1024, False, False, id="no_tvm_ffi-7-1024-1024"),
        pytest.param(7, 7168, 2112, True, True, id="autotune-7-7168-2112"),
    ],
)
def test_cute_dsl_fp8_block_scale_gemm(m, k, n, use_tvm_ffi, run_autotune,
                                       monkeypatch):
    a, b = _make_bf16_gemm_inputs(m, n, k, seed=0)
    act_a_fp8, act_a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
    act_b_fp8, act_b_sf = per_block_cast_to_fp8(b)
    output_expected = a.float() @ b.float().t()

    if run_autotune:
        tuner = isolate_autotuner_cache(monkeypatch)
        _cap_valid_tactics(monkeypatch,
                           cute_dsl_custom_ops.CuteDSLFp8BlackwellRunner)
        with autotune(skip_dynamic_tuning_buckets=True):
            tuned = torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(
                act_a_fp8,
                act_b_fp8,
                act_a_sf,
                act_b_sf,
                use_tvm_ffi=use_tvm_ffi)
        assert_autotuned(tuner)
        cute_dsl_output = assert_autotuner_cache_hit(
            tuner,
            lambda: torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(act_a_fp8,
                                                                 act_b_fp8,
                                                                 act_a_sf,
                                                                 act_b_sf,
                                                                 use_tvm_ffi=
                                                                 use_tvm_ffi),
        )
        torch.testing.assert_close(cute_dsl_output, tuned, rtol=0, atol=0)
    else:
        cute_dsl_output = torch.ops.trtllm.cute_dsl_fp8_gemm_blackwell(
            act_a_fp8, act_b_fp8, act_a_sf, act_b_sf, use_tvm_ffi=use_tvm_ffi)

    _assert_fp8_close(cute_dsl_output, output_expected, max_diff=1e-3)


@pytest.mark.skipif(
    getSMVersion() not in (90, 89, 120, 121),
    reason="The test is for Hopper, Ada, and SM120 family only. "
    "Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize("k, n", _BMM_SHAPES)
@pytest.mark.parametrize("m", _BMM_MS)
@pytest.mark.parametrize("num_groups", _BMM_GROUPS)
def test_fp8_block_scale_bmm(m, k, n, num_groups):
    if isSM120Family():
        torch.random.manual_seed(0)
        a = torch.randn((m, num_groups, k), device="cuda", dtype=torch.bfloat16)
        b = torch.randn(
            (num_groups, n, k), device="cuda", dtype=torch.bfloat16) / (k**0.5)
        a_fp8, a_scales = fp8_utils.per_token_quant_and_transform(
            a, need_permute102=True)
        b_fp8, b_scales = per_block_cast_to_fp8_e8m0(b)
        b_scales = fp8_utils.transform_sf_into_required_layout(
            b_scales,
            mn=n,
            k=k,
            recipe=(1, 128, 128),
            num_groups=num_groups,
            is_sfa=False)
    else:
        a, b, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(
            num_groups, m, n, k, seed=0)

    output_expected = torch.einsum("mgk,gnk->gmn", a.float(), b.float())
    output = torch.empty((num_groups, m, n),
                         device="cuda",
                         dtype=torch.bfloat16)

    torch.ops.trtllm.fp8_block_scaling_bmm_out(a_fp8, b_fp8, a_scales, b_scales,
                                               output)
    _assert_fp8_close(output, output_expected, max_diff=1e-3)


@pytest.mark.skipif(
    getSMVersion() != 89,
    reason="The test exercises SM89 dispatch tiers only. Current SM is %d." %
    getSMVersion(),
)
@pytest.mark.parametrize(
    "m, k, n",
    [
        # Small-M / single-K-tile (32x128@S3 tier)
        (1, 128, 128),
        # Unaligned M and partial N block (n % 128 != 0)
        (137, 512, 2112),
        # Single-wave TileM=64 (64x128@S3 tier on 128-SM Ada)
        (256, 4096, 4096),
        # Unaligned M with single K-tile (64x128@S2 tier on 128-SM Ada, K=128)
        (500, 128, 4096),
        # Multi-wave TileM=64 prefill (64x128@S2 tier)
        (1024, 4096, 4096),
    ],
)
def test_fp8_block_scale_gemm_sm89_dispatch_tiers(m, k, n):
    a, b = _make_bf16_gemm_inputs(m, n, k, seed=0)
    act_a_fp8, act_a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
    act_b_fp8, act_b_sf = per_block_cast_to_fp8(b)

    output_expected = a.float() @ b.float().t()
    output = torch.ops.trtllm.fp8_block_scaling_gemm(act_a_fp8, act_b_fp8,
                                                     act_a_sf, act_b_sf)
    _assert_fp8_close(output, output_expected, max_diff=1e-3)


@pytest.mark.skipif(
    getSMVersion() != 89,
    reason="The test exercises SM89 BMM dispatch tiers only. Current SM is %d."
    % getSMVersion(),
)
@pytest.mark.parametrize(
    "num_groups, m, k, n",
    [
        # Small-M / single-K-tile (32x128@S3 tier)
        (4, 17, 128, 256),
        # Unaligned M across multiple groups
        (8, 137, 512, 384),
        # Single-wave TileM=64 with partial-M rows (64x128@S3 tier on 128/142-SM Ada)
        (32, 57, 512, 512),
        # High-wave batched shapes (64x128@S2 tier, including partial-M K=128 MLA shape)
        (16, 256, 512, 512),
        (128, 57, 128, 512),
    ],
)
def test_fp8_block_scale_bmm_sm89_dispatch_tiers(num_groups, m, k, n):
    a, b, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(num_groups,
                                                                  m,
                                                                  n,
                                                                  k,
                                                                  seed=0)

    output_expected = torch.einsum("mgk,gnk->gmn", a.float(), b.float())
    output = torch.empty((num_groups, m, n),
                         device="cuda",
                         dtype=torch.bfloat16)

    torch.ops.trtllm.fp8_block_scaling_bmm_out(a_fp8, b_fp8, a_scales, b_scales,
                                               output)
    _assert_fp8_close(output, output_expected, max_diff=1e-3)


@pytest.mark.skipif(
    not isSM120Family(),
    reason="The test is for SM120 only. Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize("k, n", [(7168, 2112), (2048, 7168)])
@pytest.mark.parametrize(
    "num_rows, num_experts, top_k",
    [(7, 16, 5), (64, 4, 3), (128, 8, 4)],
)
def test_fp8_block_scale_moe_gemm(num_rows, num_experts, top_k, k, n):
    torch.random.manual_seed(0)
    expert_ids = torch.randint(0,
                               num_experts, (num_rows, top_k),
                               device="cuda",
                               dtype=torch.int)
    token_per_expert = torch.bincount(expert_ids.flatten(),
                                      minlength=num_experts).long()
    token_offset = torch.cat([
        torch.zeros((1, ), device="cuda", dtype=torch.long),
        torch.cumsum(token_per_expert, dim=0),
    ])

    total_rows = int(token_per_expert.sum().item())
    a = torch.randn((total_rows, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn(
        (num_experts, n, k), device="cuda", dtype=torch.bfloat16) / (k**0.5)
    output_expected = torch.zeros((total_rows, n),
                                  device="cuda",
                                  dtype=torch.float32)
    for i in range(num_experts):
        start = token_offset[i]
        end = token_offset[i + 1]
        if start < end:
            output_expected[start:end] = a[start:end].float() @ b[i].float().t()

    fp8_b, sf_b = per_block_cast_to_fp8_e8m0(b)
    sf_b = fp8_utils.transform_sf_into_required_layout(
        sf=sf_b,
        mn=n,
        k=k,
        recipe=(1, 128, 128),
        num_groups=num_experts,
        is_sfa=False,
    )
    dummy_sfa = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    output = torch.ops.trtllm.fp8_block_scaling_moe_gemm(
        a, fp8_b, dummy_sfa, sf_b, token_offset)
    _assert_fp8_close(output, output_expected, max_diff=1e-3)


@_SKIP_NOT_SM100_CUTE_DSL
@pytest.mark.parametrize(
    "m, k, n, num_groups, use_tvm_ffi, run_autotune",
    [(m, k, n, g, True, False) for k, n in _BMM_SHAPES for m in _BMM_MS
     for g in _BMM_GROUPS] +
    [
        pytest.param(
            7, 2048, 7168, 8, False, False, id="no_tvm_ffi-7-2048-7168-8"),
        pytest.param(7, 7168, 2112, 8, True, True, id="autotune-7-7168-2112-8"),
    ],
)
def test_cute_dsl_fp8_block_scale_bmm(m, k, n, num_groups, use_tvm_ffi,
                                      run_autotune, monkeypatch):
    a, b, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(num_groups,
                                                                  m,
                                                                  n,
                                                                  k,
                                                                  seed=0)
    output_expected = torch.einsum("mgk,gnk->gmn", a.float(), b.float())
    output = torch.empty((num_groups, m, n),
                         device="cuda",
                         dtype=torch.bfloat16)

    if run_autotune:
        tuner = isolate_autotuner_cache(monkeypatch)
        _cap_valid_tactics(monkeypatch,
                           cute_dsl_custom_ops.CuteDSLFp8BlackwellBmmRunner)
        with autotune(skip_dynamic_tuning_buckets=True):
            torch.ops.trtllm.cute_dsl_fp8_bmm_blackwell(a_fp8,
                                                        b_fp8,
                                                        a_scales,
                                                        b_scales,
                                                        output,
                                                        use_tvm_ffi=use_tvm_ffi)
        assert_autotuned(tuner)
        tuned = output.clone()
        output.fill_(float("nan"))
        assert_autotuner_cache_hit(
            tuner,
            lambda: torch.ops.trtllm.cute_dsl_fp8_bmm_blackwell(a_fp8,
                                                                b_fp8,
                                                                a_scales,
                                                                b_scales,
                                                                output,
                                                                use_tvm_ffi=
                                                                use_tvm_ffi),
        )
        torch.testing.assert_close(output, tuned, rtol=0, atol=0)
    else:
        torch.ops.trtllm.cute_dsl_fp8_bmm_blackwell(a_fp8,
                                                    b_fp8,
                                                    a_scales,
                                                    b_scales,
                                                    output,
                                                    use_tvm_ffi=use_tvm_ffi)

    _assert_fp8_close(output, output_expected, max_diff=1e-3)


@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE,
                    reason="The test requires CuTe DSL support.")
def test_cute_dsl_fp8_block_scale_bmm_autotune_profiles() -> None:
    batch_size, n, k = 2, 128, 128

    def make_inputs(m: int) -> list[torch.Tensor]:
        scale_m = (m + 3) // 4 * 4
        return [
            torch.empty((batch_size, m, k)),
            torch.empty((batch_size, n, k)),
            torch.empty((batch_size, k // 128, scale_m)),
            torch.empty((batch_size, n // 128, k // 128)),
            torch.empty((batch_size, m, n)),
        ]

    tuning_config = (
        cute_dsl_custom_ops.CuteDSLFp8BlackwellBmmRunner.tuning_config)
    profiles = AutoTuner()._optimization_profiles(tuning_config,
                                                  make_inputs(m=7))
    profile_shapes = [profile.get_opt_shapes() for profile in profiles]
    assert [(shapes[0][1], shapes[2][2], shapes[4][1])
            for shapes in profile_shapes] == [
                (1, 4, 1),
                (2, 4, 2),
                (4, 4, 4),
                (7, 8, 7),
            ]

    def cache_profile(m: int) -> tuple[tuple[int, ...], ...]:
        input_shapes = tuple(tensor.shape for tensor in make_inputs(m))
        return AutoTuner._find_nearest_profile(
            input_shapes,
            tuning_config.dynamic_tensor_specs,
            tuning_config.constraint_specs,
            tuning_config.tune_max_num_tokens,
        )

    assert cache_profile(5) == cache_profile(7)


@_SKIP_NOT_SM100_CUTE_DSL
@pytest.mark.parametrize("split_k", [2, 4, 8])
def test_cute_dsl_fp8_block_scale_gemm_split_k(split_k, monkeypatch):
    """The full sweep splits long K for small N, and every split launch
    (also inside a CUDA graph) computes the product."""
    torch.random.manual_seed(0)
    m, n, k = 64, 512, 7168
    a = (torch.randn(
        (m, k), device="cuda") * _k_block_magnitudes(k)).to(torch.bfloat16)
    b = (torch.randn((n, k), device="cuda") * _k_block_magnitudes(k) /
         (k**0.5)).to(torch.bfloat16)
    a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
    b_fp8, b_sf = per_block_cast_to_fp8(b)
    inputs = [a_fp8, b_fp8, a_sf, b_sf]
    expected = a.float() @ b.float().t()

    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLFp8BlackwellRunner()
    tactic = (False, (128, 128), (1, 1), "m", 1, split_k)
    assert tactic in runner.get_valid_tactics(inputs, None)

    _assert_fp8_close(runner(inputs, tactic=tactic), expected, max_diff=1e-3)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = runner(inputs, tactic=tactic)
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_fp8_close(output, expected, max_diff=1e-3)


@_SKIP_NOT_SM100_CUTE_DSL
@pytest.mark.parametrize("split_k", [2, 4, 8])
def test_cute_dsl_fp8_block_scale_bmm_split_k(split_k, monkeypatch):
    """The full sweep splits long K for small N when the output holds exactly
    M rows, and every split launch zeroes the output first."""
    torch.random.manual_seed(0)
    num_groups, m, n, k = 4, 64, 512, 7168
    a_mag = _k_block_magnitudes(k)
    b_mag = _k_block_magnitudes(k) / (k**0.5)
    a, b, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(
        num_groups, m, n, k, seed=0, a_magnitudes=a_mag, b_magnitudes=b_mag)
    output = torch.empty((num_groups, m, n),
                         device="cuda",
                         dtype=torch.bfloat16)
    inputs = [a_fp8, b_fp8, a_scales, b_scales, output]
    expected = torch.einsum("mgk,gnk->gmn", a.float(), b.float())

    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLFp8BlackwellBmmRunner()
    tactic = (False, (128, 128), (1, 1), "m", 1, split_k)
    assert tactic in runner.get_valid_tactics(inputs, None)
    taller_output = torch.empty((num_groups, m + 8, n),
                                device="cuda",
                                dtype=torch.bfloat16)
    assert all(
        len(t) < 6
        for t in runner.get_valid_tactics(inputs[:4] + [taller_output], None))

    output.fill_(float("nan"))
    runner(inputs, tactic=tactic)
    torch.cuda.synchronize()
    _assert_fp8_close(output, expected, max_diff=1e-3)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        runner(inputs, tactic=tactic)
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _assert_fp8_close(output, expected, max_diff=1e-3)


@_SKIP_NOT_SM100_CUTE_DSL
@pytest.mark.parametrize("m", [7, 200])
def test_cute_dsl_fp8_block_scale_gemm_tile_shapes(m, monkeypatch):
    """Every MMA tile of the SM100 blockwise GEMM computes the product,
    including N = 32/64 tiles and a partial-N tail (n = 336)."""
    k = 1024
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLFp8BlackwellRunner()
    # n=384 aligns with all tile N (32/64/128); n=336 leaves a partial tail
    # for every tile N while reusing the compiled kernels in kernel_cache.
    for n in (384, 336):
        torch.random.manual_seed(0)
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        b = (torch.randn((n, k), device="cuda") * _n_block_magnitudes(n, k)).to(
            torch.bfloat16)
        a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
        b_fp8, b_sf = per_block_cast_to_fp8(b)
        expected = _dequantize_1x128(a_fp8, a_sf) @ _dequantize_128x128(
            b_fp8, b_sf).t()

        inputs = [a_fp8, b_fp8, a_sf, b_sf]
        for tactic in _sm100_fp8_tile_shape_tactics(runner, inputs):
            output = runner(inputs, tactic=tactic)
            torch.cuda.synchronize()
            _assert_matches_dequantized(output, expected, (n, tactic))
            # The next tactic's output is likely allocated in this memory.
            output.fill_(float("nan"))


@_SKIP_NOT_SM100_CUTE_DSL
@pytest.mark.parametrize("m", [7, 200])
def test_cute_dsl_fp8_block_scale_bmm_tile_shapes(m, monkeypatch):
    """Every MMA tile of the SM100 blockwise BMM computes the product,
    including N = 32/64 tiles and a partial-N tail (n = 336)."""
    k, num_groups = 1024, 3
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLFp8BlackwellBmmRunner()
    for n in (384, 336):
        _, _, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(
            num_groups, m, n, k, seed=0, b_magnitudes=_n_block_magnitudes(n, k))
        expected = _dequantize_1x128(a_fp8, a_scales) @ _dequantize_128x128(
            b_fp8, b_scales).transpose(1, 2)
        output = torch.empty((num_groups, m, n),
                             device="cuda",
                             dtype=torch.bfloat16)

        inputs = [a_fp8, b_fp8, a_scales, b_scales, output]
        for tactic in _sm100_fp8_tile_shape_tactics(runner, inputs):
            output.fill_(float("nan"))
            runner(inputs, tactic=tactic)
            torch.cuda.synchronize()
            _assert_matches_dequantized(output, expected, (n, tactic))


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize(
    "m, k, n, use_tvm_ffi, run_autotune",
    [(m, k, n, True, False) for k, n in _GEMM_SHAPES for m in _GEMM_MS] + [
        pytest.param(7, 1024, 1024, False, False, id="no_tvm_ffi-7-1024-1024"),
        pytest.param(7, 7168, 2112, True, True, id="autotune-7-7168-2112"),
    ],
)
def test_cute_dsl_fp8_block_scale_gemm_rubin(m, k, n, use_tvm_ffi, run_autotune,
                                             monkeypatch):
    a, b = _make_bf16_gemm_inputs(m, n, k, seed=0)
    act_a_fp8, act_a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
    act_b_fp8, act_b_sf = per_block_cast_to_fp8(b)
    output_expected = a.float() @ b.float().t()

    if run_autotune:
        tuner = isolate_autotuner_cache(monkeypatch)
        _cap_valid_tactics(monkeypatch,
                           cute_dsl_custom_ops.CuteDSLFp8RubinGemmRunner)
        with autotune(skip_dynamic_tuning_buckets=True):
            tuned = torch.ops.trtllm.cute_dsl_fp8_gemm_rubin(
                act_a_fp8,
                act_b_fp8,
                act_a_sf,
                act_b_sf,
                use_tvm_ffi=use_tvm_ffi)
        assert_autotuned(tuner)
        cute_dsl_output = assert_autotuner_cache_hit(
            tuner,
            lambda: torch.ops.trtllm.cute_dsl_fp8_gemm_rubin(act_a_fp8,
                                                             act_b_fp8,
                                                             act_a_sf,
                                                             act_b_sf,
                                                             use_tvm_ffi=
                                                             use_tvm_ffi),
        )
        torch.testing.assert_close(cute_dsl_output, tuned, rtol=0, atol=0)
    else:
        cute_dsl_output = torch.ops.trtllm.cute_dsl_fp8_gemm_rubin(
            act_a_fp8, act_b_fp8, act_a_sf, act_b_sf, use_tvm_ffi=use_tvm_ffi)

    _assert_fp8_close(cute_dsl_output, output_expected, max_diff=1e-3)


@_SKIP_NOT_SM107_CUTE_DSL
def test_cute_dsl_mxfp8_gemm_rubin_k128_replicated_scales(monkeypatch):
    """Connect K128 quantization to the dense kernel's K32 SF contract."""
    m, n, k = 1, 128, 512
    a, b, a_fp8, b_fp8, a_sf, b_sf, _ = _make_rubin_mxfp8_k128_inputs(
        m, n, k, seed=0, b_scale=1.0 / (k**0.5))

    tuner = isolate_autotuner_cache(monkeypatch)
    _cap_valid_tactics(monkeypatch,
                       cute_dsl_custom_ops.CuteDSLBlockScaledRubinLinear)
    with autotune(skip_dynamic_tuning_buckets=True):
        output = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            a_fp8, b_fp8, a_sf, b_sf)

    # The in-place variant writes into a caller-owned buffer (DSv4 o_b_proj).
    inplace_output = torch.empty_like(output)
    with autotune(skip_dynamic_tuning_buckets=True):
        torch.ops.trtllm.cute_dsl_mxfp8_gemm_inplace_rubin(
            a_fp8, b_fp8, a_sf, b_sf, inplace_output)
    assert_autotuned(tuner)
    inplace_output.fill_(float("nan"))
    assert_autotuner_cache_hit(
        tuner,
        lambda: torch.ops.trtllm.cute_dsl_mxfp8_gemm_inplace_rubin(
            a_fp8, b_fp8, a_sf, b_sf, inplace_output),
    )

    expected = a.float() @ b.float().t()
    alpha = cute_dsl_custom_ops._get_mxfp8_gemm_alpha(a.device)
    seen_alphas = []
    real_get_alpha = cute_dsl_custom_ops._get_mxfp8_gemm_alpha

    def _get_alpha_spy(device):
        cached = real_get_alpha(device)
        seen_alphas.append(cached)
        return cached

    # After the one-time warmup above, the steady-state call must reuse the
    # cached scalar instead of filling a fresh one.
    with mock.patch.object(
            cute_dsl_custom_ops,
            "_get_mxfp8_gemm_alpha",
            side_effect=_get_alpha_spy,
    ), mock.patch.object(
            torch,
            "ones",
            side_effect=AssertionError("unexpected per-call fill"),
    ):
        output = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            a_fp8, b_fp8, a_sf, b_sf)

    assert len(seen_alphas) == 1 and seen_alphas[0] is alpha
    _assert_fp8_close(output, expected, max_diff=2e-3)
    _assert_fp8_close(inplace_output, expected, max_diff=2e-3)
    _assert_fp8_close(inplace_output, output, max_diff=1e-5)


def test_mxfp8_alpha_cache_rejects_first_init_during_capture():
    """A capture cannot perform the per-device cache's one-time allocation."""
    device = torch.device("cuda", 31415)
    assert device not in cute_dsl_custom_ops._MXFP8_GEMM_ALPHA_CACHE

    with mock.patch.object(torch.cuda,
                           "device") as device_guard, mock.patch.object(
                               torch.cuda,
                               "is_current_stream_capturing",
                               return_value=True):
        with pytest.raises(RuntimeError,
                           match="run one eager GEMM warmup first"):
            cute_dsl_custom_ops._get_mxfp8_gemm_alpha(device)

    device_guard.assert_called_once_with(device)
    assert device not in cute_dsl_custom_ops._MXFP8_GEMM_ALPHA_CACHE


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The test requires SM107 CuTe DSL support.",
)
def test_cute_dsl_dsv4_qb_gemm_fused_rmsnorm_rope_quant_profiles():
    runner = cute_dsl_custom_ops.CuteDSLDsv4QbGemmFusedRmsnormRopeQuantRunner()
    tuner = AutoTuner()
    k, n = 1536, 128 * 512

    def make_profile_inputs(m: int):
        return [
            torch.empty((m, k), dtype=torch.float8_e4m3fn, device="meta"),
            torch.empty((n, k), dtype=torch.float8_e4m3fn, device="meta"),
            torch.empty((128 * (k // 32), ), dtype=torch.uint8, device="meta"),
            torch.empty((n * (k // 32), ), dtype=torch.uint8, device="meta"),
            torch.empty((m, 64, 2), dtype=torch.float32, device="meta"),
            torch.empty((2, ), dtype=torch.int32, device="meta"),
            torch.empty((1, ), dtype=torch.int32, device="meta"),
            torch.empty((m, ), dtype=torch.int32, device="meta"),
            torch.empty((1, ), dtype=torch.float32, device="meta"),
        ]

    small_profile_ms = {
        profile.get_opt_shapes()[0][0]
        for profile in tuner._optimization_profiles(runner.tuning_config,
                                                    make_profile_inputs(8192))
    }
    assert small_profile_ms == {32, 128, 192, 256}

    large_profile_ms = {
        profile.get_opt_shapes()[0][0]
        for profile in tuner._optimization_profiles(
            runner.large_m_tuning_config, make_profile_inputs(16384))
    }
    assert large_profile_ms == {32, 128, 192, 256, 16384}


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize("m", [1, 128, 192, 256])
def test_cute_dsl_dsv4_qb_gemm_fused_rmsnorm_rope_quant(m, monkeypatch):
    """Validate production decode shapes, autotuning, and CUDA Graph replay."""
    num_heads, head_dim, nope_dim, k = 128, 512, 448, 1536
    n = num_heads * head_dim
    eps = 1e-6
    a, b = _make_bf16_gemm_inputs(m, n, k, seed=17)

    a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(a)
    ref_a_fp8, ref_a_sf = torch.ops.trtllm.fp8_quantize_1x128(a, use_ue8m0=True)
    a_sf_k128 = ref_a_sf[:, :m].t().contiguous().float()
    assert torch.equal(a_fp8.view(torch.uint8), ref_a_fp8.view(torch.uint8))
    b_fp8, b_sf_k128 = per_block_cast_to_fp8_e8m0(b)
    b_sf = fp8_utils.transform_k128_scales_to_cutedsl_mxfp8_layout(b_sf_k128,
                                                                   mn=n,
                                                                   k=k)

    position_ids = torch.arange(m, dtype=torch.int32, device="cuda")
    batch_size = min(m, 32)
    tokens_per_sequence = torch.full((batch_size, ),
                                     m // batch_size,
                                     dtype=torch.int32,
                                     device="cuda")
    tokens_per_sequence[:m % batch_size] += 1
    cu_q_seqlens = torch.cat([
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        tokens_per_sequence.cumsum(0, dtype=torch.int32),
    ])
    kv_cache_lengths = tokens_per_sequence.clone()
    quant_scale_qkv = torch.ones(1, dtype=torch.float32, device="cuda")

    rope_dim = head_dim - nope_dim
    freq_idx = torch.arange(0, rope_dim, 2, dtype=torch.float32, device="cuda")
    inv_freq = 1.0 / (10000.0**(freq_idx / rope_dim))
    angles = torch.outer(position_ids.float(), inv_freq)
    duplicated_angles = torch.cat([angles, angles], dim=-1)
    cos_sin_cache = torch.stack(
        [duplicated_angles.cos(),
         duplicated_angles.sin()], dim=-1).contiguous()

    def run_fusion():
        return torch.ops.trtllm.cute_dsl_dsv4_qb_gemm_fused_rmsnorm_rope_quant(
            a_fp8,
            b_fp8,
            a_sf,
            b_sf,
            cos_sin_cache,
            cu_q_seqlens,
            kv_cache_lengths,
            position_ids,
            quant_scale_qkv,
            eps,
        )

    a_scale = a_sf_k128.repeat_interleave(128, dim=1)[:, :k]
    b_scale = b_sf_k128.repeat_interleave(128, dim=0)[:n].repeat_interleave(
        128, dim=1)[:, :k]
    q_proj = ((a_fp8.float() * a_scale) @ (b_fp8.float() * b_scale).t()).to(
        torch.bfloat16)
    q_proj = q_proj.view(m, num_heads, head_dim).float()
    inv_rms = torch.rsqrt(q_proj.square().mean(dim=-1, keepdim=True) + eps)
    normed = q_proj * inv_rms

    expected_nope = normed[..., :nope_dim].to(torch.float8_e4m3fn)
    q_pe = normed[..., nope_dim:].to(torch.bfloat16).float()
    coefficient = cos_sin_cache[position_ids.long(), :rope_dim //
                                2].unsqueeze(1)
    q0, q1 = q_pe[..., 0::2], q_pe[..., 1::2]
    cos, sin = coefficient[..., 0], coefficient[..., 1]
    rotated = torch.stack([cos * q0 - sin * q1, cos * q1 + sin * q0],
                          dim=-1).flatten(-2)
    expected_rope = rotated.to(torch.bfloat16).to(torch.float8_e4m3fn)
    expected = torch.cat([expected_nope, expected_rope], dim=-1)

    def check_output(actual):
        actual = actual.view(m, num_heads, head_dim)
        torch.testing.assert_close(
            actual[..., :nope_dim].float(),
            expected[..., :nope_dim].float(),
            rtol=0.25,
            atol=2.0**-8,
        )
        torch.testing.assert_close(
            actual[..., nope_dim:].float(),
            expected[..., nope_dim:].float(),
            rtol=0.25,
            atol=2.0**-5,
        )

    runner = cute_dsl_custom_ops.CuteDSLDsv4QbGemmFusedRmsnormRopeQuantRunner()
    tactic_inputs = [
        a_fp8, b_fp8, a_sf, b_sf, cos_sin_cache, cu_q_seqlens, kv_cache_lengths,
        position_ids, quant_scale_qkv
    ]
    # Exercise the eager fallback and every registered tactic.
    check_output(run_fusion())
    for tactic in runner._tactics:
        check_output(runner(tactic_inputs, tactic=tactic, eps=eps))

    if m == 128:
        tuner = isolate_autotuner_cache(monkeypatch)
        custom_op = "trtllm::cute_dsl_dsv4_qb_gemm_fused_rmsnorm_rope_quant"
        with autotune():
            run_fusion()
        torch.cuda.synchronize()
        assert tuner.stats.tuned_op_profiled_configs.get(custom_op, 0) >= 4
        assert not tuner.stats.failed_profiling_count.get(custom_op, set())

        # Batch metadata stays out of the cache key: a different sequence count
        # with the same M reuses the tuned tactic.
        other_batch_inputs = [
            a_fp8,
            b_fp8,
            a_sf,
            b_sf,
            cos_sin_cache,
            torch.tensor([0, m], dtype=torch.int32, device="cuda"),
            torch.tensor([m], dtype=torch.int32, device="cuda"),
            position_ids,
            quant_scale_qkv,
        ]
        for inputs in (other_batch_inputs, tactic_inputs):
            is_cache_hit, *_ = tuner.profiling_cache.search_cache(
                custom_op, [runner], tuple(tuner._get_input_sizes(inputs)),
                runner.tuning_config)
            assert is_cache_hit

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run_fusion()
        quant_scale_qkv.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(output) == 0
        quant_scale_qkv.fill_(1.0)
        graph.replay()
        torch.cuda.synchronize()
        check_output(output)


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The test requires SM107 CuTe DSL support.",
)
def test_cute_dsl_blockscaled_rubin_runner_hierarchy():
    assert issubclass(cute_dsl_custom_ops.CuteDSLNVFP4RubinLinear,
                      cute_dsl_custom_ops.CuteDSLBlockScaledRubinLinear)
    assert issubclass(cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear,
                      cute_dsl_custom_ops.CuteDSLBlockScaledRubinLinear)
    assert (cute_dsl_custom_ops.CuteDSLNVFP4RubinLinear.kernel_cache
            is not cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear.kernel_cache)


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize(
    "m,n,k,mma_tiler,mma_inst_shape,use_prefetch",
    [
        (4096, 7168, 384, (128, 192, 128), (128, 192, 64), True),
        (1024, 768, 7168, (256, 64, 128), (256, 64, 64), True),
        (2048, 8192, 1536, (256, 192, 128), (256, 192, 64), True),
        (8192, 7168, 2048, (256, 256, 128), (256, 256, 64), False),
    ],
)
def test_cute_dsl_mxfp8_gemm_rubin_mixed_clusters_multi_wave(
        m, n, k, mma_tiler, mma_inst_shape, use_prefetch, monkeypatch):
    """Mixed cluster shapes must share one persistent tile partition."""
    a, b, a_fp8, b_fp8, a_sf, b_sf, alpha = _make_rubin_mxfp8_k128_inputs(
        m, n, k, seed=41)
    inputs = [a_fp8, b_fp8, a_sf, b_sf, alpha]

    base_tactic = (
        "base",
        mma_tiler,
        mma_inst_shape,
        (2, 1),
        False,
        use_prefetch,
        "static",
        "m",
        1,
    )
    mixed_tactic = (
        "mixed_clusters",
        mma_tiler,
        mma_inst_shape,
        (4, 2),
        (2, 1),
        False,
        use_prefetch,
        "static",
        "m",
    )
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear(
        output_dtype=torch.bfloat16, use_tvm_ffi=True)
    tactics = runner.get_valid_tactics(inputs, None)
    assert base_tactic in tactics
    assert mixed_tactic in tactics

    base_output = runner(inputs, tactic=base_tactic)
    mixed_output = runner(inputs, tactic=mixed_tactic)
    torch.cuda.synchronize()

    expected = a.float() @ b.float().t()
    _assert_fp8_close(base_output, expected, max_diff=1e-3)
    _assert_fp8_close(mixed_output, expected, max_diff=1e-3)
    torch.testing.assert_close(mixed_output, base_output, rtol=0, atol=0)


@_SKIP_NOT_SM107_CUTE_DSL
def test_cute_dsl_mxfp8_gemm_rubin_mixed_clusters_clc_dynamic_prefetch_multi_wave(
        monkeypatch):
    """Mixed-cluster MXFP8 supports CLC scheduling with prefetch enabled."""
    m, n, k = 4096, 2048, 512
    a, b, a_fp8, b_fp8, a_sf, b_sf, alpha = _make_rubin_mxfp8_k128_inputs(
        m, n, k, seed=42)
    inputs = [a_fp8, b_fp8, a_sf, b_sf, alpha]

    static_tactic = (
        "mixed_clusters",
        (256, 256, 128),
        (256, 256, 64),
        (4, 2),
        (2, 1),
        False,
        True,
        "static",
        "m",
    )
    dynamic_tactic = (*static_tactic[:-2], "clc_dynamic", "m")
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear(
        output_dtype=torch.bfloat16, use_tvm_ffi=True)
    valid_tactics = runner.get_valid_tactics(inputs, None)
    for raster_order in ("m", "n"):
        tactic = (*static_tactic[:-2], "static", raster_order)
        assert tactic in valid_tactics
    assert dynamic_tactic in valid_tactics
    unsafe_dynamic_tactic = (*static_tactic[:-2], "clc_dynamic", "n")
    assert unsafe_dynamic_tactic not in valid_tactics

    static_output = runner(inputs, tactic=static_tactic)
    dynamic_output = runner(inputs, tactic=dynamic_tactic)
    torch.cuda.synchronize()

    expected = a.float() @ b.float().t()
    _assert_fp8_close(static_output, expected, max_diff=1e-3)
    _assert_fp8_close(dynamic_output, expected, max_diff=1e-3)
    torch.testing.assert_close(dynamic_output, static_output, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("m", "n", "batch_size", "use_2cta_instrs", "cluster_shape_mn", "expected"),
    [
        # 64 x 1024 = 65536 single-CTA clusters: one past the grid-Z limit.
        (8192, 65536, 1, False, (1, 1), False),
        (8192, 65472, 1, False, (1, 1), True),
        # Split-K multiplies the L extent of the launch.
        (8192, 32768, 2, False, (1, 1), False),
        # Larger clusters reduce the cluster count.
        (8192, 65536, 1, False, (2, 1), True),
        # 2-CTA instructions halve the per-CTA M tile, doubling the CTAs.
        (8192, 32768, 1, True, (2, 1), True),
    ],
)
def test_clc_raster_n_launchable_grid(m, n, batch_size, use_2cta_instrs,
                                      cluster_shape_mn, expected):
    assert cute_dsl_custom_ops._clc_raster_n_has_launchable_grid(
        m, n, batch_size, (128, 64), use_2cta_instrs,
        cluster_shape_mn) is expected


@pytest.mark.parametrize(
    ("scheduler_mode", "raster_order", "n", "expected"),
    [
        # A raster-N CLC tactic reused for a shape past the grid-Z limit.
        ("clc_dynamic", "n", 65536, "m"),
        ("clc_dynamic", "n", 65472, "n"),
        # The grid-Z limit applies to CLC raster-N only, as in get_valid_tactics.
        ("static", "n", 65536, "n"),
        ("clc_dynamic", "m", 65536, "m"),
    ],
)
def test_launchable_raster_order_falls_back_past_grid_z(scheduler_mode,
                                                        raster_order, n,
                                                        expected):
    assert cute_dsl_custom_ops._launchable_raster_order(scheduler_mode,
                                                        raster_order, 8192, n,
                                                        1, (128, 64), False,
                                                        (1, 1)) == expected


@_SKIP_NOT_SM107_CUTE_DSL
def test_cute_dsl_mxfp8_gemm_rubin_rejects_clc_grid_z_overflow(monkeypatch):
    """CLC raster-N tactics must not exceed CUDA's grid-Z limit."""
    m, n, k = 8192, 65536, 1536
    a_fp8 = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    b_fp8 = torch.empty((n, k), device="cuda", dtype=torch.float8_e4m3fn)
    a_sf = torch.empty((393216, ), device="cuda", dtype=torch.uint8)
    b_sf = torch.empty((3145728, ), device="cuda", dtype=torch.uint8)
    alpha = torch.ones((), dtype=torch.float32, device="cuda")
    inputs = [a_fp8, b_fp8, a_sf, b_sf, alpha]

    invalid_tactic = (
        "base",
        (128, 64, 128),
        (128, 64, 64),
        (1, 1),
        False,
        True,
        "clc_dynamic",
        "n",
        1,
    )
    valid_tactic = (*invalid_tactic[:-2], "m", 1)
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    tactics = cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear(
        output_dtype=torch.bfloat16,
        use_tvm_ffi=True).get_valid_tactics(inputs, None)

    assert invalid_tactic not in tactics
    assert valid_tactic in tactics


@_SKIP_NOT_SM107_CUTE_DSL
def test_cute_dsl_mxfp8_gemm_rubin_clc_dynamic_prefetch_multi_wave(monkeypatch):
    """CLC dynamic scheduling supports Boolean-enabled prefetch."""
    m, n, k = 2048, 8192, 1536
    a, b, a_fp8, b_fp8, a_sf, b_sf, alpha = _make_rubin_mxfp8_k128_inputs(
        m, n, k, seed=43)
    inputs = [a_fp8, b_fp8, a_sf, b_sf, alpha]

    static_tactic = (
        "base",
        (256, 256, 128),
        (256, 256, 64),
        (4, 2),
        False,
        True,
        "static",
        "m",
        1,
    )
    dynamic_tactic = (
        "base",
        (256, 256, 128),
        (256, 256, 64),
        (4, 2),
        False,
        True,
        "clc_dynamic",
        "n",
        1,
    )
    split_k_tactic = (*dynamic_tactic[:-1], 4)
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLMXFP8RubinLinear(
        output_dtype=torch.bfloat16, use_tvm_ffi=True)
    valid_tactics = runner.get_valid_tactics(inputs, None)
    assert static_tactic in valid_tactics
    assert dynamic_tactic in valid_tactics
    assert split_k_tactic in valid_tactics
    for scheduler_mode in ("static", "clc_dynamic"):
        for raster_order in ("m", "n"):
            tactic = (*static_tactic[:-3], scheduler_mode, raster_order, 1)
            assert tactic in valid_tactics

    static_output = runner(inputs, tactic=static_tactic)
    dynamic_output = runner(inputs, tactic=dynamic_tactic)
    split_k_output = runner(inputs, tactic=split_k_tactic)
    torch.cuda.synchronize()

    expected = a.float() @ b.float().t()
    _assert_fp8_close(static_output, expected, max_diff=1e-3)
    _assert_fp8_close(dynamic_output, expected, max_diff=1e-3)
    _assert_fp8_close(split_k_output, expected, max_diff=1e-3)
    torch.testing.assert_close(dynamic_output, static_output, rtol=0, atol=0)


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize(
    "m, use_tvm_ffi",
    [(1, True), (7, True), (128, True), (7, False)],
)
def test_cute_dsl_fp8_block_scale_bmm_rubin(m, use_tvm_ffi):
    k, n, num_groups = 4096, 1024, 8
    a, b, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(num_groups,
                                                                  m,
                                                                  n,
                                                                  k,
                                                                  seed=0)
    output_expected = torch.einsum("mgk,gnk->gmn", a.float(), b.float())
    output = torch.empty((num_groups, m, n),
                         device="cuda",
                         dtype=torch.bfloat16)
    torch.ops.trtllm.cute_dsl_fp8_bmm_rubin(
        a_fp8,
        b_fp8,
        a_scales,
        b_scales,
        output,
        use_tvm_ffi=use_tvm_ffi,
    )
    _assert_fp8_close(output, output_expected, max_diff=1e-3)

    if m == 7 and use_tvm_ffi:
        eager_output = output.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.trtllm.cute_dsl_fp8_bmm_rubin(
                a_fp8,
                b_fp8,
                a_scales,
                b_scales,
                output,
                use_tvm_ffi=use_tvm_ffi,
            )
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, eager_output, rtol=0, atol=0)


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize("m", [7, 300])
def test_cute_dsl_fp8_block_scale_bmm_rubin_tile_shapes(m, monkeypatch):
    """Every MMA tile of the SM107 blockwise BMM, including 256-row tiles and
    a partial-N tail (n = 336)."""
    # 8 K tiles wrap the A/B pipeline; 3 N tiles and 3 groups give every CTA
    # several persistent tiles.
    k, num_groups = 1024, 3
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", None)
    runner = cute_dsl_custom_ops.CuteDSLFp8RubinBmmRunner()
    clusters = {False: ((1, 1), (2, 2)), True: ((2, 1), (2, 2))}

    for n in (384, 336):
        a, b, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(
            num_groups, m, n, k, seed=0)
        output_expected = torch.einsum("mgk,gnk->gmn", a.float(), b.float())
        output = torch.empty((num_groups, m, n),
                             device="cuda",
                             dtype=torch.bfloat16)

        inputs = [a_fp8, b_fp8, a_scales, b_scales, output]
        tactics = [
            tactic for tactic in runner.get_valid_tactics(inputs, None)
            if tactic[3] in clusters[tactic[0]]
        ]
        assert len({tactic[:3] for tactic in tactics}) == 4

        # Run 128-row CTA tiles before 256-row tiles regardless of order.
        tactics.sort(key=lambda t: t[1][0] // (2 if t[0] else 1))
        outputs_128_rows = {}
        for tactic in tactics:
            use_2cta_instrs, mma_tiler, mma_inst_shape = tactic[:3]
            output.fill_(float("nan"))
            runner(inputs, tactic=tactic)
            torch.cuda.synchronize()
            _assert_fp8_close(output,
                              output_expected,
                              max_diff=1e-3,
                              msg=(n, tactic))
            # A 256-row tile runs the same MMAs and FP32 promotion per element
            # as the 128-row tile of its instruction.
            if mma_tiler[0] // (2 if use_2cta_instrs else 1) == 128:
                outputs_128_rows.setdefault(mma_inst_shape, output.clone())
            else:
                torch.testing.assert_close(output,
                                           outputs_128_rows[mma_inst_shape],
                                           rtol=0,
                                           atol=0)


def _allocate_fp8_bmm_quant_outputs(a_fp8, b_fp8):
    num_groups, m, _ = a_fp8.shape
    n = b_fp8.shape[1]
    flat_n = num_groups * n
    fp8_output = torch.empty((m, flat_n),
                             dtype=torch.float8_e4m3fn,
                             device=a_fp8.device)
    fp8_batched = fp8_output.view(m, num_groups, n).permute(1, 0, 2)
    scale_numel = ((m + 127) // 128 * 128 *
                   (((flat_n + 31) // 32 + 3) // 4 * 4))
    packed_scale = torch.empty((scale_numel, ),
                               dtype=torch.uint8,
                               device=a_fp8.device)
    return fp8_output, fp8_batched, packed_scale


def _valid_fp8_bmm_quant_scale_indices(m, flat_n, device):
    sf_k_padded = ((flat_n + 31) // 32 + 3) // 4 * 4
    num_sf_k = ((flat_n + 127) // 128) * 4
    rows = torch.arange(m, dtype=torch.int64, device=device)[:, None]
    sf_k = torch.arange(num_sf_k, dtype=torch.int64, device=device)[None, :]
    offsets = ((((rows // 128) *
                 (sf_k_padded // 4) + sf_k // 4) * 32 + rows % 32) * 4 +
               (rows % 128) // 32) * 4 + sf_k % 4
    return offsets.reshape(-1)


def _assert_valid_fp8_bmm_quant_scales_equal(
    fused_scale: torch.Tensor,
    ref_scale: torch.Tensor,
    m: int,
    flat_n: int,
    msg: Any = None,
) -> None:
    indices = _valid_fp8_bmm_quant_scale_indices(m, flat_n, fused_scale.device)
    err_msg = msg("scale mismatch") if callable(msg) else msg
    assert torch.equal(
        fused_scale.view(-1)[indices],
        ref_scale.contiguous().view(-1)[indices]), err_msg


def _assert_fp8_bmm_quant_matches(
    fused_fp8: torch.Tensor,
    fused_scale: torch.Tensor,
    ref_fp8: torch.Tensor,
    ref_scale: torch.Tensor,
    m: int,
    flat_n: int,
    msg: Any = None,
) -> None:
    _assert_valid_fp8_bmm_quant_scales_equal(fused_scale,
                                             ref_scale,
                                             m,
                                             flat_n,
                                             msg=msg)
    torch.testing.assert_close(fused_fp8.float(),
                               ref_fp8.float(),
                               rtol=0.0,
                               atol=1.0 / 16.0,
                               msg=msg)


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize("m", [1, 7, 128, 256])
def test_cute_dsl_fp8_bmm_quantize_rubin_matches_separate(m):
    k, n, num_groups = 4096, 1024, 8
    flat_n = num_groups * n
    _, _, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(num_groups,
                                                                  m,
                                                                  n,
                                                                  k,
                                                                  seed=314)

    bf16_output = torch.empty((num_groups, m, n),
                              device="cuda",
                              dtype=torch.bfloat16)
    torch.ops.trtllm.cute_dsl_fp8_bmm_rubin(a_fp8, b_fp8, a_scales, b_scales,
                                            bf16_output)
    flat_bf16 = bf16_output.permute(1, 0, 2).reshape(m, flat_n)
    ref_fp8, ref_scale = (
        torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(flat_bf16))

    fused_fp8, fused_batched, fused_scale = _allocate_fp8_bmm_quant_outputs(
        a_fp8, b_fp8)
    args = (a_fp8, b_fp8, a_scales, b_scales, fused_batched, fused_scale)
    torch.ops.trtllm.cute_dsl_fp8_bmm_quantize_rubin_out(*args)
    torch.cuda.synchronize()
    _assert_fp8_bmm_quant_matches(fused_fp8, fused_scale, ref_fp8, ref_scale, m,
                                  flat_n)

    if m == 7:
        eager_fp8 = fused_fp8.clone()
        eager_scale = fused_scale.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.trtllm.cute_dsl_fp8_bmm_quantize_rubin_out(*args)
        # 0xFF is NaN in both E4M3 and UE8M0.
        fused_fp8.view(torch.uint8).fill_(0xFF)
        fused_scale.fill_(0xFF)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(fused_fp8.view(torch.uint8),
                           eager_fp8.view(torch.uint8))
        _assert_valid_fp8_bmm_quant_scales_equal(fused_scale, eager_scale, m,
                                                 flat_n)


@_SKIP_NOT_SM107_CUTE_DSL
@pytest.mark.parametrize("m", [16, 256])
def test_cute_dsl_fp8_bmm_quantize_rubin_nvmmh_tactics(m, monkeypatch):
    """Every nvMMH-guided tactic of the fused FP8 BMM and 1x128 quantization
    matches the BF16 BMM of the same tactic quantized separately."""
    from tensorrt_llm._torch.custom_ops import \
        cutedsl_matmul_heuristics as nvmmh

    if not nvmmh.IS_NVMMH_AVAILABLE:
        pytest.skip("nvMatmulHeuristics is not installed")
    k, n, num_groups = 4096, 1024, 8
    flat_n = num_groups * n
    _, _, a_fp8, a_scales, b_fp8, b_scales = _make_fp8_bmm_inputs(num_groups,
                                                                  m,
                                                                  n,
                                                                  k,
                                                                  seed=314)
    bf16_output = torch.empty((num_groups, m, n),
                              device="cuda",
                              dtype=torch.bfloat16)
    fused_fp8, fused_batched, fused_scale = _allocate_fp8_bmm_quant_outputs(
        a_fp8, b_fp8)

    selected = []
    select_tactics = nvmmh.select_tactics

    def recording_select_tactics(ranked, max_tactics):
        selected.append(select_tactics(ranked, max_tactics))
        return selected[-1]

    monkeypatch.setattr(nvmmh, "select_tactics", recording_select_tactics)
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config",
                        NvMMHConfig(max_tactics=3))
    runner = cute_dsl_custom_ops.CuteDSLFp8RubinBmmQuantRunner()
    inputs = [a_fp8, b_fp8, a_scales, b_scales, fused_batched, fused_scale]
    tactics = runner.get_valid_tactics(inputs, None)
    # The tactics come from nvMMH, not from the full-sweep fallback.
    assert tactics and tactics == selected[-1]

    bf16_runner = cute_dsl_custom_ops.CuteDSLFp8RubinBmmRunner()
    for tactic in tactics:
        bf16_output.fill_(float("nan"))
        bf16_runner([a_fp8, b_fp8, a_scales, b_scales, bf16_output],
                    tactic=tactic)
        ref_fp8, ref_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
            bf16_output.permute(1, 0, 2).reshape(m, flat_n))
        # 0xFF is NaN in both E4M3 and UE8M0.
        fused_fp8.view(torch.uint8).fill_(0xFF)
        fused_scale.fill_(0xFF)
        runner(inputs, tactic=tactic)
        torch.cuda.synchronize()
        _assert_fp8_bmm_quant_matches(fused_fp8,
                                      fused_scale,
                                      ref_fp8,
                                      ref_scale,
                                      m,
                                      flat_n,
                                      msg=lambda msg: f"{tactic}: {msg}")


@pytest.mark.skipif(
    getSMVersion() not in (100, 107),
    reason="The kernel only supports Blackwell/Rubin. Current SM is %d." %
    getSMVersion(),
)
def test_fp8_blockscale_gemm_trtllmgen():
    """Verify arbitrary pre-quantized FP8 inputs and external FP32 scales."""
    torch.random.manual_seed(0)

    m, k, n = 128, 512, 512
    tile_size = 128
    a = torch.randn((m, k), device="cuda",
                    dtype=torch.float32).to(torch.float8_e4m3fn)
    a_scale = 2 * torch.randn(
        (k // tile_size, m), device="cuda", dtype=torch.float32)
    b = torch.randn((n, k), device="cuda",
                    dtype=torch.float32).to(torch.float8_e4m3fn)
    b_scale = 2 * torch.randn(
        (n // tile_size, k // tile_size), device="cuda", dtype=torch.float32)

    c_expected = (_dequantize_1x128(a, a_scale) @ _dequantize_128x128(
        b, b_scale).t()).float()
    c_actual = torch.ops.trtllm.fp8_block_scaling_gemm(a, b, a_scale, b_scale)
    torch.testing.assert_close(c_actual.float(),
                               c_expected,
                               atol=1e-1,
                               rtol=1e-2)


def run_test_in_subprocess(env, test_file):
    process_env = os.environ.copy()
    process_env.update(env)
    result = subprocess.run([sys.executable, "-m", "pytest", test_file, "-v"],
                            capture_output=True,
                            text=True,
                            env=process_env,
                            timeout=600)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode


@pytest.mark.skipif(
    getSMVersion() != 90,
    reason="The test is for Hopper only. Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize("env", [
    {},
    {
        "TRTLLM_DG_JIT_USE_NVCC": "1"
    },
])
def test_deep_gemm_in_subprocess(env):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    test_file = os.path.join(current_dir, "deep_gemm_tests.py")

    exit_code = run_test_in_subprocess(env, test_file)
    assert exit_code == 0, f"Test for env {env} failed with exit code {exit_code}"


@pytest.mark.skipif(
    getSMVersion() != 90,
    reason="The test is for Hopper only. Current SM is %d." % getSMVersion(),
)
def test_deep_gemm_jit_without_pip(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_pip = fake_bin / "pip"
    fake_pip.write_text("#!/bin/sh\nexit 1\n")
    fake_pip.chmod(0o755)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    test_target = os.path.join(
        current_dir,
        "deep_gemm_tests.py::test_fp8_block_scale_gemm[7-7168-2112]",
    )
    env = {
        "PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}",
        "TRTLLM_DG_CACHE_DIR": str(tmp_path / "dg_cache"),
        "TRTLLM_DG_JIT_USE_NVCC": "0",
    }
    exit_code = run_test_in_subprocess(env, test_target)
    assert exit_code == 0, (
        "DeepGEMM NVRTC JIT failed when pip on PATH cannot locate tensorrt_llm")


@pytest.mark.skipif(
    getSMVersion() != 90,
    reason="The test is for Hopper only. Current SM is %d." % getSMVersion(),
)
def test_deep_gemm_seeded_cache_hit_without_headers(tmp_path):
    cache_dir = tmp_path / "dg_cache"
    seed_code = (
        "import torch, tensorrt_llm\n"
        "torch.manual_seed(0)\n"
        "a = torch.randn((16, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "b = torch.randn((256, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "aq, asf = torch.ops.trtllm.fp8_quantize_1x128(a)\n"
        "bq = b.to(torch.float8_e4m3fn)\n"
        "bsf = torch.ones((2, 2), device='cuda', dtype=torch.float32)\n"
        "out = torch.ops.trtllm.fp8_block_scaling_gemm(aq, bq, asf, bsf)\n"
        "torch.cuda.synchronize()\n"
        "assert tuple(out.shape) == (16, 256)\n")
    seed_env = os.environ.copy()
    seed_env["TRTLLM_DG_JIT_DUMP_CUBIN"] = "1"
    seed_env["TRTLLM_DG_JIT_USE_NVCC"] = "0"
    seed_env["TRTLLM_DG_CACHE_DIR"] = str(cache_dir)
    seed_res = subprocess.run(
        [sys.executable, "-c", seed_code],
        capture_output=True,
        text=True,
        env=seed_env,
        timeout=600,
    )
    assert seed_res.returncode == 0, seed_res.stdout + seed_res.stderr

    # Build a shadow package tree omitting include/ without mutating the install.
    shadow_site, shadow_pkg, check_env = stage_headerless_trtllm_package(
        tmp_path)

    expected_missing = str(shadow_pkg / "include" / "deep_gemm")
    check_code = (
        "import pathlib, sys, torch, tensorrt_llm\n"
        "shadow_pkg = pathlib.Path(sys.argv[1]).resolve()\n"
        "expected_missing = sys.argv[2]\n"
        "assert pathlib.Path(tensorrt_llm.__file__).parent.resolve() == shadow_pkg\n"
        "torch.manual_seed(0)\n"
        "a1 = torch.randn((16, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "b1 = torch.randn((256, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "aq1, asf1 = torch.ops.trtllm.fp8_quantize_1x128(a1)\n"
        "bq1 = b1.to(torch.float8_e4m3fn)\n"
        "bsf1 = torch.ones((2, 2), device='cuda', dtype=torch.float32)\n"
        "out1 = torch.ops.trtllm.fp8_block_scaling_gemm(aq1, bq1, asf1, bsf1)\n"
        "torch.cuda.synchronize()\n"
        "assert tuple(out1.shape) == (16, 256)\n"
        "a2 = torch.randn((32, 512), device='cuda', dtype=torch.bfloat16) / 512\n"
        "b2 = torch.randn((512, 512), device='cuda', dtype=torch.bfloat16) / 512\n"
        "aq2, asf2 = torch.ops.trtllm.fp8_quantize_1x128(a2)\n"
        "bq2 = b2.to(torch.float8_e4m3fn)\n"
        "bsf2 = torch.ones((4, 4), device='cuda', dtype=torch.float32)\n"
        "try:\n"
        "    torch.ops.trtllm.fp8_block_scaling_gemm(aq2, bq2, asf2, bsf2)\n"
        "except RuntimeError as exc:\n"
        "    msg = str(exc)\n"
        "    assert 'NVRTC compilation failed' in msg, msg\n"
        "    assert expected_missing in msg, msg\n"
        "else:\n"
        "    raise AssertionError('Expected RuntimeError on cold miss without headers')\n"
    )
    check_env["TRTLLM_DG_JIT_USE_NVCC"] = "0"
    check_env["TRTLLM_DG_CACHE_DIR"] = str(cache_dir)
    check_res = subprocess.run(
        [sys.executable, "-c", check_code,
         str(shadow_pkg), expected_missing],
        capture_output=True,
        text=True,
        cwd=str(shadow_site),
        env=check_env,
        timeout=600,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr


@pytest.mark.skipif(
    getSMVersion() != 90,
    reason="The test is for Hopper only. Current SM is %d." % getSMVersion(),
)
def test_deep_gemm_nvrtc_recovers_after_restoring_cuda_headers(tmp_path):
    import json
    import pathlib

    import tensorrt_llm

    real_pkg = pathlib.Path(tensorrt_llm.__file__).resolve().parent
    real_include = real_pkg / "include"
    real_deep_gemm = real_include / "deep_gemm"
    cuda_headers = ("cuda_bf16.h", "cuda_bf16.hpp", "cuda_fp16.h",
                    "cuda_fp16.hpp", "cuda_fp8.h", "cuda_fp8.hpp")
    # Match resolveDeepGemmIncludeDirs() search order (include/ before
    # include/cuda/include) and restore via relative forwarding headers backed
    # by fixed directory symlinks ("flat" / "nested") so arbitrary installation
    # paths (including non-ASCII, quotes, or backslashes) work and each header
    # keeps its source directory for quoted sibling includes.
    cuda_header_roots = (("flat", real_include),
                         ("nested", real_include / "cuda" / "include"))
    cuda_header_sources = {
        name:
        next(
            (alias
             for alias, root in cuda_header_roots if (root / name).is_file()),
            None,
        )
        for name in cuda_headers
    }
    if not real_deep_gemm.is_dir() or any(
            path is None for path in cuda_header_sources.values()):
        pytest.skip("Packaged DeepGEMM or CUDA NVRTC headers are not present")

    shadow_site, shadow_pkg, check_env = stage_headerless_trtllm_package(
        tmp_path)
    shadow_include = shadow_pkg / "include"
    shadow_include.mkdir()
    (shadow_include / "deep_gemm").symlink_to(real_deep_gemm)
    # Leave shadow_include/cuda/include absent for the first cold NVRTC compile,
    # then populate it inside the same process after the first failure.
    cache_dir = tmp_path / "dg_cache"
    check_env["TRTLLM_DG_JIT_USE_NVCC"] = "0"
    check_env["TRTLLM_DG_CACHE_DIR"] = str(cache_dir)

    check_code = (
        "import json, pathlib, re, sys, torch, tensorrt_llm\n"
        "shadow_pkg = pathlib.Path(sys.argv[1]).resolve()\n"
        "real_include = pathlib.Path(sys.argv[2]).resolve()\n"
        "header_sources = json.loads(sys.argv[3])\n"
        "assert pathlib.Path(tensorrt_llm.__file__).parent.resolve() == shadow_pkg\n"
        "torch.manual_seed(0)\n"
        "a = torch.randn((16, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "b = torch.randn((256, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "aq, asf = torch.ops.trtllm.fp8_quantize_1x128(a)\n"
        "bq = b.to(torch.float8_e4m3fn)\n"
        "bsf = torch.ones((2, 2), device='cuda', dtype=torch.float32)\n"
        "try:\n"
        "    torch.ops.trtllm.fp8_block_scaling_gemm(aq, bq, asf, bsf)\n"
        "except RuntimeError as exc:\n"
        "    msg = str(exc)\n"
        "    assert 'NVRTC compilation failed' in msg, msg\n"
        "    assert re.search(r'kernel\\.cu\\(\\d+\\):[^\\n]*error:[^\\n]*cuda_bf16\\.h', msg), msg\n"
        "else:\n"
        "    raise AssertionError('Expected NVRTC failure while packaged CUDA headers are absent')\n"
        "cuda_dst = shadow_pkg / 'include' / 'cuda' / 'include'\n"
        "cuda_dst.mkdir(parents=True)\n"
        "alias_dirs = {'flat': real_include, 'nested': real_include / 'cuda' / 'include'}\n"
        "for alias in sorted(set(header_sources.values())):\n"
        "    (cuda_dst / alias).symlink_to(alias_dirs[alias])\n"
        "for name, alias in header_sources.items():\n"
        "    (cuda_dst / name).write_text(f'#include \"{alias}/{name}\"\\n', encoding='utf-8')\n"
        "out = torch.ops.trtllm.fp8_block_scaling_gemm(aq, bq, asf, bsf)\n"
        "torch.cuda.synchronize()\n"
        "assert tuple(out.shape) == (16, 256) and torch.isfinite(out).all()\n")
    check_res = subprocess.run(
        [
            sys.executable, "-c", check_code,
            str(shadow_pkg),
            str(real_include),
            json.dumps(cuda_header_sources)
        ],
        capture_output=True,
        text=True,
        cwd=str(shadow_site),
        env=check_env,
        timeout=600,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr


@pytest.mark.skipif(
    getSMVersion() != 90,
    reason="The test is for Hopper only. Current SM is %d." % getSMVersion(),
)
def test_deep_gemm_nvcc_failure_propagates_diagnostics_and_cleans_tmp(tmp_path):
    import pathlib
    import shutil

    import tensorrt_llm

    real_pkg = pathlib.Path(tensorrt_llm.__file__).resolve().parent
    real_deep_gemm = real_pkg / "include" / "deep_gemm"
    if not real_deep_gemm.is_dir() or shutil.which("nvcc") is None:
        pytest.skip("Packaged DeepGEMM headers or nvcc are not available")

    shadow_site, shadow_pkg, check_env = stage_headerless_trtllm_package(
        tmp_path)
    shadow_dg = shadow_pkg / "include" / "deep_gemm"
    shadow_dg.mkdir(parents=True)
    for entry in real_deep_gemm.iterdir():
        if entry.name == "fp8_gemm_impl.cuh":
            continue
        (shadow_dg / entry.name).symlink_to(entry)
    (shadow_dg /
     "fp8_gemm_impl.cuh").write_text('#error "SYNTHETIC_NVCC_BROKEN_HEADER"\n')

    cache_dir = tmp_path / "dg_cache"
    check_env["TRTLLM_DG_JIT_USE_NVCC"] = "1"
    check_env["TRTLLM_DG_CACHE_DIR"] = str(cache_dir)

    check_code = (
        "import pathlib, sys, torch, tensorrt_llm\n"
        "shadow_pkg = pathlib.Path(sys.argv[1]).resolve()\n"
        "cache_dir = pathlib.Path(sys.argv[2]).resolve()\n"
        "assert pathlib.Path(tensorrt_llm.__file__).parent.resolve() == shadow_pkg\n"
        "torch.manual_seed(0)\n"
        "a = torch.randn((16, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "b = torch.randn((256, 256), device='cuda', dtype=torch.bfloat16) / 256\n"
        "aq, asf = torch.ops.trtllm.fp8_quantize_1x128(a)\n"
        "bq = b.to(torch.float8_e4m3fn)\n"
        "bsf = torch.ones((2, 2), device='cuda', dtype=torch.float32)\n"
        "for attempt in range(2):\n"
        "    try:\n"
        "        torch.ops.trtllm.fp8_block_scaling_gemm(aq, bq, asf, bsf)\n"
        "    except RuntimeError as exc:\n"
        "        msg = str(exc)\n"
        "        assert 'NVCC compilation failed' in msg, msg\n"
        "        assert 'SYNTHETIC_NVCC_BROKEN_HEADER' in msg, msg\n"
        "    else:\n"
        "        raise AssertionError(f'Expected NVCC failure on attempt {attempt}')\n"
        "    tmp_dir = cache_dir / 'tmp'\n"
        "    leftovers = list(tmp_dir.iterdir()) if tmp_dir.exists() else []\n"
        "    assert leftovers == [], f'Leftover tmp entries after attempt {attempt}: {leftovers}'\n"
    )
    check_res = subprocess.run(
        [sys.executable, "-c", check_code,
         str(shadow_pkg),
         str(cache_dir)],
        capture_output=True,
        text=True,
        cwd=str(shadow_site),
        env=check_env,
        timeout=600,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr
