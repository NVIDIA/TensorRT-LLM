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
"""Coverage for Kimi K3's CuTe-only FP8 weight-read linear.

This module is hand-built rather than a ``Linear`` + ``FP8BlockScalesLinearMethod``,
so the shipping FP8-block-scale tests never reach it. These tests pin the
single-scale loader contract and the specialized quant + CuTe path.
"""

import pytest
import torch
from _torch.helpers import calc_diff, per_block_cast_to_fp8
from utils.util import getSMVersion

from tensorrt_llm._torch.autotuner import AutoTuner, NvMMHConfig
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
    _get_kimi_k3_mxfp8_tuning_buckets,
    _kimi_k3_mxfp8_tuning_bucket,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm._torch.modules.fp8_block_scale_weight_read_linear import (
    Fp8BlockScaleWeightReadLinear as K3Fp8Linear,
)

# K3-representative (out, in) projections, all 128-aligned.
SHAPES = [(512, 1024), (2048, 1024)]
MS = [1, 32, 128]

# The Rubin MXFP8 weight-read path needs both SM107 and the internal CuTe DSL
# build; keep the predicate local so the gate does not depend on a helper that
# lives outside this change.
RUBIN = pytest.mark.skipif(
    getSMVersion() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="needs SM107 with Rubin CuTe DSL support",
)


def _ref(x, w):
    return (x.float() @ w.float().t()).to(x.dtype)


def _check(out, expected, tag):
    assert out.dtype == expected.dtype, tag
    assert out.shape == expected.shape, tag
    assert torch.isfinite(out).all(), f"{tag}: non-finite output"
    diff = calc_diff(out, expected)
    assert diff < 5e-3, f"{tag}: calc_diff={diff}"


def _make(out_features, in_features, seed=0):
    torch.random.manual_seed(seed)
    w = (
        torch.randn((out_features, in_features), device="cuda", dtype=torch.bfloat16)
        / in_features**0.5
    )
    weight, weight_scale = K3Fp8Linear.quantize_weight(w)
    return w, K3Fp8Linear(weight, weight_scale, out_features)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
@pytest.mark.parametrize("out_features, in_features", SHAPES)
@pytest.mark.parametrize("m", MS)
def test_forward_matches_bf16(m, out_features, in_features):
    """The CuTe-only path must preserve the FP8 block-scale numerics."""
    w, mod = _make(out_features, in_features)
    x = torch.randn((m, in_features), device="cuda", dtype=torch.bfloat16)
    out = mod(x)
    _check(out, _ref(x, w), f"m={m} n={out_features} k={in_features}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
@pytest.mark.parametrize(
    "m,n,k",
    [(m, n, 1536) for m in (1, 8, 32) for n in (128, 512)] + [(8, 512, 2048), (8, 512, 1280)],
)
def test_fine_grained_mxfp8_preserves_cancellation(m: int, n: int, k: int) -> None:
    """Keep a representable residual when large K partitions cancel."""
    x = torch.ones((m, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones((n, k), device="cuda", dtype=torch.bfloat16)
    weight[:, k // 2 :] = -1
    weight[:, -1] = -0.5
    # All operands are exactly representable in E4M3 with power-of-two scales.
    # The full dot product is 0.5, but rounding large partials to BF16 loses it.
    activation, activation_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(x)
    weight_fp8, weight_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(weight)
    expected = torch.full((m, n), 0.5, device="cuda", dtype=torch.bfloat16)

    tuner = AutoTuner.get()
    with tuner.capture() as tactics:
        actual = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            activation, weight_fp8, activation_scale, weight_scale, fine_grained_m=True
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    saw_split_k_four = False
    saved_activation = None
    if m == 8:
        activation_bytes = activation.view(torch.uint8)
        saved_activation = activation_bytes, activation_bytes.clone()
    for config in tactics:
        tactic = config[0][1]
        is_split_k_four = tactic[0] == "base" and tactic[8] == 4
        # The 10-tile case specifically exercises an uneven four-way split.
        if k == 1280 and not is_split_k_four:
            continue
        with tuner.replay(config):
            actual = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                activation, weight_fp8, activation_scale, weight_scale, fine_grained_m=True
            )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if saved_activation is not None:
            activation_bytes, original_bytes = saved_activation
            graph = torch.cuda.CUDAGraph()
            with tuner.replay(config), torch.cuda.graph(graph):
                replayed = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                    activation, weight_fp8, activation_scale, weight_scale, fine_grained_m=True
                )
            activation_bytes.zero_()
            graph.replay()
            torch.testing.assert_close(replayed, torch.zeros_like(expected), rtol=0, atol=0)
            activation_bytes.copy_(original_bytes)
            graph.replay()
            torch.testing.assert_close(replayed, expected, rtol=0, atol=0)
        saw_split_k_four |= is_split_k_four
        if k == 1280:
            break
    assert saw_split_k_four, "Cancellation must be checked with four FP32 split planes"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
@pytest.mark.parametrize("m", [8, 65, 256])
def test_fine_grained_mxfp8_tactics_match_reference(m: int) -> None:
    """Check split-plane addressing with distinct rows and columns, including tails."""
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randint(-2, 3, (m, 1536), generator=generator, device="cuda").to(torch.bfloat16)
    weight = torch.randint(-2, 3, (512, 1536), generator=generator, device="cuda").to(
        torch.bfloat16
    )
    # Integer operands and their dot products are exact in FP8 and FP32,
    # respectively, so only the final BF16 conversion may round.
    expected = (x.float() @ weight.float().T).to(torch.bfloat16)
    activation, activation_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(x)
    weight_fp8, weight_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(weight)
    if m == 256:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        tuner = AutoTuner.get()
        with torch.cuda.stream(stream):

            def run_direct():
                return torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                    activation,
                    weight_fp8,
                    activation_scale,
                    weight_scale,
                    fine_grained_m=True,
                    use_tvm_ffi=False,
                )

            with tuner.capture() as tactics:
                run_direct()
            for config in tactics:
                tactic = config[0][1]
                if tactic[0] == "base" and not tactic[4] and tactic[8] == 4:
                    with tuner.replay(config):
                        actual = run_direct()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    break
            else:
                pytest.fail("No unswapped split-K=4 tactic for the direct CuTe launch")
        return
    tuner = AutoTuner.get()
    with tuner.capture() as tactics:
        torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            activation, weight_fp8, activation_scale, weight_scale, fine_grained_m=True
        )
    num_tactics = 0
    for config in tactics:
        with tuner.replay(config):
            first = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                activation, weight_fp8, activation_scale, weight_scale, fine_grained_m=True
            )
            second = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
                activation, weight_fp8, activation_scale, weight_scale, fine_grained_m=True
            )
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, first, rtol=0, atol=0)
        num_tactics += 1
    assert num_tactics > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
def test_fine_grained_mxfp8_bounds_cached_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tactic selected at a smaller M must respect the runtime memory bound."""
    from tensorrt_llm._torch.custom_ops import cutedsl_matmul_heuristics as nvmmh

    # Guide both shapes with the same swizzled candidates. Only the smaller
    # shape fits four planes, while two planes fit both.
    two = nvmmh.KernelConfig(
        cta=(128, 128, 128),
        cluster=(1, 1),
        split_k=2,
        swizzle=4,
        cta_order=0,
        stages=1,
        warp=(0, 0, 0),
        instr=(0, 0, 0),
        score=0.0,
    )
    four = two._replace(split_k=4, swizzle=2)

    def query(problem, count, is_valid, **kwargs):
        return [candidate for candidate in (two, four) if is_valid(candidate)]

    monkeypatch.setattr(nvmmh, "query", query)
    # The injected configs both use one CTA, regardless of the installed nvMMH version.
    monkeypatch.setattr(nvmmh, "pairs_ctas", lambda config: False)
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config", NvMMHConfig(max_tactics=4))
    n, k = 7168, 7168
    weight = torch.ones((n, k), device="cuda", dtype=torch.bfloat16)
    small = torch.ones((512, k), device="cuda", dtype=torch.bfloat16)
    large = torch.ones((768, k), device="cuda", dtype=torch.bfloat16)
    weight_fp8, weight_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(weight)
    small_fp8, small_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(small)
    large_fp8, large_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(large)
    tuner = AutoTuner.get()
    with tuner.capture() as large_tactics:
        torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            large_fp8, weight_fp8, large_scale, weight_scale, fine_grained_m=True
        )
    assert {config[0][1][8:] for config in large_tactics} == {(2, 4)}
    with tuner.capture() as tactics:
        torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            small_fp8, weight_fp8, small_scale, weight_scale, fine_grained_m=True
        )
    for config in tactics:
        tactic = config[0][1]
        if tactic[0] == "base" and tactic[8] == 4:
            break
    else:
        pytest.fail("No split-K=4 tactic available for the smaller workload")

    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with tuner.replay(config):
        output = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin(
            large_fp8, weight_fp8, large_scale, weight_scale, fine_grained_m=True
        )
    torch.cuda.synchronize()
    temporary_bytes = (
        torch.cuda.max_memory_allocated()
        - allocated_before
        - output.numel() * output.element_size()
    )
    assert temporary_bytes <= 64 * 1024 * 1024
    torch.testing.assert_close(output, torch.full_like(output, k), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
def test_forward_prequantized_matches_bf16():
    """D-Spark's fused KDA output must use the same CuTe scale ABI."""
    w, mod = _make(512, 1024, seed=9)
    x = torch.randn((16, 1024), device="cuda", dtype=torch.bfloat16)
    activation, activation_scale = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0(x)

    out = mod.forward_prequantized(activation, activation_scale)

    _check(out, _ref(x, w), "prequantized")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
def test_forward_uses_specialized_quant(monkeypatch):
    """Every call must use the specialized quantizer and fine-M runner."""
    _, mod = _make(512, 1024, seed=8)
    x = torch.randn((64, 1024), device="cuda", dtype=torch.bfloat16)
    mod(x)

    quant_calls = []
    fine_grained_m = []
    real_quant = torch.ops.trtllm.fp8_quantize_1x128_cutedsl_ue8m0
    real_gemm = torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin

    class _QuantSpy:
        def __call__(self, *args, **kwargs):
            quant_calls.append(args[0].shape[0])
            return real_quant(*args, **kwargs)

    class _GemmSpy:
        def __call__(self, *args, **kwargs):
            fine_grained_m.append(kwargs["fine_grained_m"])
            return real_gemm(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.ops.trtllm, "fp8_quantize_1x128_cutedsl_ue8m0", _QuantSpy())
        patch.setattr(torch.ops.trtllm, "cute_dsl_mxfp8_gemm_rubin", _GemmSpy())
        mod(x)
        mod(x)

    assert quant_calls == [64, 64]
    assert fine_grained_m == [True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
def test_single_cute_scale_is_built_on_rubin():
    """The CuTe layout must be prepared at load time, not during capture."""
    _, mod = _make(2048, 1024, seed=5)
    assert mod.weight_scale.numel() > 0
    assert mod.weight_scale.dtype is torch.uint8
    assert not hasattr(mod, "weight_scale_mx")
    assert not hasattr(mod, "gemm_alpha")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
def test_checkpoint_pair_carries_cute_scale():
    """A fused checkpoint FP8 pair must be prepared into the CuTe scale layout."""
    in_features, parts = 1024, [512, 512]
    torch.random.manual_seed(6)
    weights, scales = [], []
    for p in parts:
        wp = torch.randn((p, in_features), device="cuda", dtype=torch.bfloat16) / in_features**0.5
        q, s = per_block_cast_to_fp8(wp)
        weights.append(q)
        scales.append(s.float())

    weight, weight_scale = K3Fp8Linear._prepare_weights(
        torch.cat(weights, dim=0), torch.cat(scales, dim=0)
    )
    mod = K3Fp8Linear(weight, weight_scale, sum(parts))
    assert mod.weight_scale.numel() > 0
    assert mod.weight_scale.dtype is torch.uint8
    assert not hasattr(mod, "gemm_alpha")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
def test_weight_preparation_returns_only_cute_pair():
    """Both construction routes return exactly FP8 weight + prepared scale."""
    torch.random.manual_seed(7)
    w = torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16) / 32
    assert len(K3Fp8Linear.quantize_weight(w)) == 2

    q, s = per_block_cast_to_fp8(w)
    assert len(K3Fp8Linear._prepare_weights(q, s.float())) == 2


@RUBIN
def test_kimi_k3_fine_m_tuning_uses_hybrid_buckets():
    low_m = (1, 2, 4, 8, *range(16, 193, 16))
    assert _get_kimi_k3_mxfp8_tuning_buckets(17) == low_m[:5]
    assert _get_kimi_k3_mxfp8_tuning_buckets(65) == (*low_m[:8], 80)
    assert _get_kimi_k3_mxfp8_tuning_buckets(192) == low_m
    assert _get_kimi_k3_mxfp8_tuning_buckets(193) == (*low_m, 256)
    assert _get_kimi_k3_mxfp8_tuning_buckets(4096) == (
        *low_m,
        256,
        512,
        1024,
        2048,
        4096,
    )
    assert tuple(
        _kimi_k3_mxfp8_tuning_bucket(m)
        for m in (
            1,
            3,
            5,
            8,
            9,
            15,
            16,
            17,
            31,
            32,
            64,
            65,
            79,
            80,
            128,
            129,
            191,
            192,
            193,
            255,
            256,
            511,
            512,
        )
    ) == (
        1,
        2,
        4,
        8,
        8,
        8,
        16,
        16,
        16,
        32,
        64,
        80,
        80,
        80,
        128,
        144,
        192,
        192,
        256,
        256,
        256,
        512,
        512,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.skipif(getSMVersion() not in (100, 103, 107), reason="needs SM100/SM103/SM107")
@pytest.mark.parametrize("m", [1, 16, 17, 64, 96, 97, 256])
def test_forward_nvfp4_matches_gemm_then_fp4_quantize(m):
    """latent_down's NVFP4 output: where the projection emits it (SM107 only), the routed
    experts' NVFP4 input of the low-M GEMM at the route's tactic, bit for bit."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers the trtllm ops)
    from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm as low_m

    _, linear = _make(3584, 7168, seed=m)
    linear.post_load_weights()
    # The model's own gate is the kernel's route check: SM107 with the Rubin-capable
    # CuTe DSL build (a build without it serves no NVFP4 output even on SM107).
    expected_max_m = 256 if IS_CUTLASS_DSL_RUBIN_AVAILABLE and getSMVersion() == 107 else 0
    assert linear.emits_nvfp4(m) == (m <= expected_max_m)
    assert not linear.emits_nvfp4(expected_max_m + 1)
    if not linear.emits_nvfp4(m):
        return
    x = torch.randn((m, 7168), device="cuda", dtype=torch.bfloat16)
    global_sf = torch.tensor([448.0 * 6 / 8.0], device="cuda")
    codes, scales = linear.forward_nvfp4(x, global_sf)

    tactic = low_m.nvfp4_out_tactic(m, 3584, 7168)
    y = torch.empty((m, 3584), device="cuda", dtype=torch.bfloat16)
    low_m.run_low_m_gemm(x, linear.weight, linear._low_m_weight_scale, y, tactic=tactic)
    ref_codes, ref_scales = torch.ops.trtllm.fp4_quantize(y, global_sf, 16, False, False)
    assert torch.equal(codes, ref_codes)
    assert torch.equal(scales.view(-1), ref_scales.view(-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@RUBIN
@pytest.mark.parametrize("rows", [1, 64, 128, 129, 170, 256])
def test_takes_prequantized_input_caps_at_one_scale_block(rows):
    """``takes_prequantized_input`` hands over at most one 128-row R128c4 scale block: the
    prequantized kernel's folded scale load does not advance to a second row block, so a
    wider forward keeps handing BF16 rows to ``forward``."""
    _, linear = _make(3584, 7168, seed=11)
    expected = 1 <= rows <= min(128, linear._low_m.kernel_max_m)
    assert linear.takes_prequantized_input(rows) == expected
