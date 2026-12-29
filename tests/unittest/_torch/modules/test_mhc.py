# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tests for the Multi-Head Hyper-Connection (mHC) module.
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from utils.quantized_activation import assert_mxfp8_close
from utils.util import skip_pre_blackwell

import tensorrt_llm._torch.modules.mhc.hyper_connection as hyper_connection
from tensorrt_llm._torch.modules.mhc.hyper_connection import HCHead, mHC
from tensorrt_llm._torch.modules.mhc.mhc_lowm import mhc_post_collapse_norm
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner

BENCH_WARMUP = 50
BENCH_ITERS = 200

timing_stats = defaultdict(dict)


def _mhc_fused_hc_mma_available() -> bool:
    try:
        from tensorrt_llm._torch.modules.mhc.mhc_cuda import _fused_hc_mma_supported

        return _fused_hc_mma_supported()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Vanilla (PyTorch) reference implementations for correctness testing
# ---------------------------------------------------------------------------


def _sinkhorn_normalize_ref(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def vanilla_pre_mapping(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    mult: int,
    norm_eps: float,
    eps: float,
    sinkhorn_eps: float,
    post_mult_value: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference pre_mapping implementation in pure PyTorch."""
    assert mult == x.shape[-2]
    residual_flat = x.flatten(-2, -1).float()
    sqrsum = residual_flat.square().sum(-1)
    mixes = residual_flat @ fn.T * (sqrsum.unsqueeze(-1) / fn.shape[-1] + norm_eps).rsqrt()
    scale_expanded = torch.cat(
        [
            scale[0].expand(mult),
            scale[1].expand(mult),
            scale[2].expand(mult * mult),
        ],
    )
    mixes = mixes * scale_expanded + base
    pre_mix = mixes[:, :mult].sigmoid().unsqueeze(-1) + eps
    post_mix = (mixes[:, mult : 2 * mult].sigmoid() * post_mult_value).unsqueeze(-1)
    res_mix = mixes[:, 2 * mult :].view(-1, mult, mult)
    res_mix = _sinkhorn_normalize_ref(res_mix, repeat=sinkhorn_iters, eps=sinkhorn_eps)
    layer_input = (x * pre_mix).sum(-2).bfloat16()
    return post_mix, res_mix, layer_input


def vanilla_post_mapping(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
) -> torch.Tensor:
    """Reference post_mapping implementation in pure PyTorch."""
    term2 = torch.bmm(comb_res_mix.mT, residual.float())
    return (x.float().unsqueeze(-2) * post_layer_mix + term2).bfloat16()


def vanilla_hc_head(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    eps: float,
) -> torch.Tensor:
    """Reference HCHead forward implementation in pure PyTorch."""
    shape, dtype = x.size(), x.dtype
    x = x.flatten(-2, -1).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, fn) * rsqrt
    pre = torch.sigmoid(mixes * scale + base) + eps
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)
    return y.to(dtype)


# ---------------------------------------------------------------------------
# Profiling helpers (from bench_dg_vs_fma_nsys.py)
# ---------------------------------------------------------------------------


def profile_fn(fn, warmup=BENCH_WARMUP, iters=BENCH_ITERS):
    """Return dict of {kernel_name: avg_us} for all CUDA kernels."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    result = {}
    for evt in prof.key_averages():
        if evt.self_device_time_total > 0:
            result[evt.key] = evt.self_device_time_total / evt.count
    return result


def profile_fn_total(fn, warmup: int = BENCH_WARMUP, iters: int = BENCH_ITERS) -> float:
    """Return average per-iter kernel time (us) via torch.profiler.

    Sums `self_device_time_total` (microseconds) across every CUDA event
    recorded between start() and stop() and divides by `iters`. This
    captures the true per-iter kernel time and excludes host-side gaps
    between launches (e.g. between post_mapping and pre_mapping in the
    unfused path), regardless of how kernel counts differ across paths.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    total_us = sum(evt.self_device_time_total for evt in prof.key_averages())
    return total_us / iters


def sum_kernel_times(timings, filters):
    """Sum times for kernel names matching any filter substring."""
    total = 0.0
    for name, us in timings.items():
        if any(f in name for f in filters):
            total += us
    return total


def sum_all_kernel_times(timings):
    """Sum all GPU kernel times."""
    return sum(timings.values())


# ---------------------------------------------------------------------------
# Test data generators
# ---------------------------------------------------------------------------


class _PreData(TypedDict):
    residual: torch.Tensor
    fn: torch.Tensor
    hc_scale: torch.Tensor
    hc_base: torch.Tensor
    rms_eps: float
    hc_pre_eps: float
    hc_sinkhorn_eps: float
    hc_post_mult_value: float
    sinkhorn_repeat: int


def generate_pre_data(
    n: int,
    hc_mult: int,
    hidden_size: int,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
) -> _PreData:
    """Generate test data for big fuse operator."""
    torch.random.manual_seed(42)

    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    device = "cuda"

    residual = (
        (torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device) / hidden_size)
        .mul(1 + torch.arange(hc_mult, device=device).mul(0.01).view(1, -1, 1))
        .bfloat16()
    )

    fn = (
        torch.randn((hc_mult3, hc_mult, hidden_size), dtype=torch.float, device=device)
        * 1e-4
        * (1 + torch.arange(hc_mult, device=device).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)

    hc_scale = torch.randn((3,), dtype=torch.float, device=device) * 0.1

    hc_base = torch.randn((hc_mult3,), dtype=torch.float, device=device) * 0.1

    return {
        "residual": residual,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "rms_eps": rms_eps,
        "hc_pre_eps": hc_pre_eps,
        "hc_sinkhorn_eps": hc_sinkhorn_eps,
        "hc_post_mult_value": hc_post_mult_value,
        "sinkhorn_repeat": sinkhorn_repeat,
    }


def generate_realistic_pre_data(
    n: int,
    hc_mult: int,
    hidden_size: int,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 1.0,
    sinkhorn_repeat: int = 20,
    seed: int = 123,
) -> _PreData:
    """Generate real-scale mHC data to catch RMS denominator regressions."""
    torch.random.manual_seed(seed)

    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    device = "cuda"

    residual = torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device).bfloat16()
    fn = (
        torch.randn((hc_mult3, hc_mult, hidden_size), dtype=torch.float, device=device) * 0.05
    ).flatten(1, 2)
    hc_scale = torch.tensor([0.10, 0.10, 0.30], dtype=torch.float, device=device)
    hc_base = torch.randn((hc_mult3,), dtype=torch.float, device=device) * 2.0

    return {
        "residual": residual,
        "fn": fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "rms_eps": rms_eps,
        "hc_pre_eps": hc_pre_eps,
        "hc_sinkhorn_eps": hc_sinkhorn_eps,
        "hc_post_mult_value": hc_post_mult_value,
        "sinkhorn_repeat": sinkhorn_repeat,
    }


def generate_post_data(
    n: int,
    hidden_size: int,
    hc_mult: int,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Generate test data for post operator."""
    torch.random.manual_seed(42)

    x = torch.randn((n, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    residual = torch.randn((n, hc_mult, hidden_size), dtype=torch.bfloat16, device=device)
    post_layer_mix = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device)
    comb_res_mix = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device)

    return {
        "x": x,
        "residual": residual,
        "post_layer_mix": post_layer_mix,
        "comb_res_mix": comb_res_mix,
    }


def generate_head_data(
    m: int,
    hidden_size: int,
    hc_mult: int,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Generate test data for post operator."""
    torch.random.manual_seed(42)

    x = torch.randn((m, hc_mult, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    hc_fn = torch.randn((hc_mult, hc_mult * hidden_size), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc_mult,), dtype=torch.float32, device=device)
    hc_scale = torch.randn((1,), dtype=torch.float32, device=device)

    return {
        "x": x,
        "hc_fn": hc_fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
    }


# ---------------------------------------------------------------------------
# Correctness + profiling tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_mhc_pre_mapping_tuning_bucket_coverage() -> None:
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcPreMappingRunner

    spec = MhcPreMappingRunner.tuning_config.dynamic_tensor_specs[0]
    for max_tokens in (1024, 1025, 8191, 8192, 8193, 13000, 13312, 16384, 32768):
        tuned_buckets = set(spec.gen_tuning_buckets(max_tokens)) | {max_tokens}
        for num_tokens in range(1, max_tokens + 1):
            bucket = spec.map_to_tuning_buckets(num_tokens)
            step = 128 if num_tokens <= 8192 else 1024
            assert num_tokens <= bucket < num_tokens + step
            assert bucket in tuned_buckets
    assert tuple(bucket for bucket in spec.gen_tuning_buckets(16384) if bucket > 8192) == (
        9216,
        10240,
        11264,
        12288,
        13312,
        14336,
        15360,
        16384,
    )


@pytest.mark.parametrize("n", [1, 32, 64, 128, 256, 512, 4096, 8192])
@pytest.mark.parametrize("hidden_size", [4096])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_pre_mapping(n: int, hidden_size: int, hc_mult: int):
    test_data = generate_pre_data(
        n=n,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )

    test_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=test_data["sinkhorn_repeat"],
        dtype=None,
        eps=test_data["hc_pre_eps"],
        norm_eps=test_data["rms_eps"],
        post_mult_value=test_data["hc_post_mult_value"],
    ).cuda()
    test_module.fn.copy_(test_data["fn"])
    test_module.scale.copy_(test_data["hc_scale"])
    test_module.base.copy_(test_data["hc_base"])

    residual = test_data["residual"]

    t = profile_fn(lambda: test_module.pre_mapping(residual))
    total_us = sum_all_kernel_times(t)
    timing_stats[("pre_mapping", n, hidden_size)]["cuda"] = total_us

    post_mix_cuda, comb_mix_cuda, layer_input_cuda = test_module.pre_mapping(residual)
    post_mix_ref, comb_mix_ref, layer_input_ref = vanilla_pre_mapping(
        residual,
        test_data["fn"],
        test_data["hc_scale"],
        test_data["hc_base"],
        hc_mult,
        test_data["rms_eps"],
        test_data["hc_pre_eps"],
        test_data["hc_sinkhorn_eps"],
        test_data["hc_post_mult_value"],
        test_data["sinkhorn_repeat"],
    )
    torch.testing.assert_close(post_mix_ref, post_mix_cuda, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(comb_mix_ref, comb_mix_cuda, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(layer_input_ref, layer_input_cuda, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("n", [64])
@pytest.mark.parametrize("hidden_size", [7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_pre_mapping_pro_hidden_size(n: int, hidden_size: int, hc_mult: int):
    test_data = generate_pre_data(
        n=n,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )

    test_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=test_data["sinkhorn_repeat"],
        dtype=None,
        eps=test_data["hc_pre_eps"],
        norm_eps=test_data["rms_eps"],
        post_mult_value=test_data["hc_post_mult_value"],
    ).cuda()
    test_module.fn.copy_(test_data["fn"])
    test_module.scale.copy_(test_data["hc_scale"])
    test_module.base.copy_(test_data["hc_base"])

    residual = test_data["residual"]

    post_mix_cuda, comb_mix_cuda, layer_input_cuda = test_module.pre_mapping(residual)
    post_mix_ref, comb_mix_ref, layer_input_ref = vanilla_pre_mapping(
        residual,
        test_data["fn"],
        test_data["hc_scale"],
        test_data["hc_base"],
        hc_mult,
        test_data["rms_eps"],
        test_data["hc_pre_eps"],
        test_data["hc_sinkhorn_eps"],
        test_data["hc_post_mult_value"],
        test_data["sinkhorn_repeat"],
    )
    torch.testing.assert_close(post_mix_ref, post_mix_cuda, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(comb_mix_ref, comb_mix_cuda, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(layer_input_ref, layer_input_cuda, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("bigfuse_bs", [128, 256, 512])
@pytest.mark.parametrize("n", [1, 32, 64, 128])
@skip_pre_blackwell
def test_mhc_pre_mapping_dg_splitk_matches_reference(
    n: int, bigfuse_bs: int, fuse_norm: bool
) -> None:
    """The DeepGEMM split-K pre-mapping tactic (16 splits) matches its no-split form and torch.

    At block size 512 and M <= 64 it runs the bulk-TMA big-fuse with the 16-split per-value sum,
    the path DeepSeek-V4's first hyper-connection boundary takes at small decode batches. With
    real-scale inputs a wrong split sum reaches the outputs; against ``dg_nosplit`` only the fp32
    summation order differs, so the comparison there is tight.
    """
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    if mhc_cuda._get_dg_fn() is None:
        pytest.skip("DeepGEMM tf32_hc_prenorm_gemm is not available")
    hidden_size, hc_mult = 7168, 4
    data = generate_realistic_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size, seed=31 + n)
    residual = data["residual"]
    runner = mhc_cuda.MhcPreMappingRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=data["rms_eps"],
        hc_pre_eps=data["hc_pre_eps"],
        hc_sinkhorn_eps=data["hc_sinkhorn_eps"],
        hc_post_mult_value=data["hc_post_mult_value"],
        sinkhorn_repeat=data["sinkhorn_repeat"],
    )
    inputs = [
        residual.view(n, hc_mult * hidden_size),
        data["fn"].contiguous(),
        residual,
        data["hc_scale"],
        data["hc_base"],
    ]
    kwargs = {}
    if fuse_norm:
        kwargs = {
            "norm_weight": (1.0 + 0.1 * torch.randn((hidden_size,), device="cuda")).bfloat16(),
            "norm_eps": 1e-6,
        }
    post_mix, comb_mix, layer_input = runner(
        inputs=inputs, tactic=("dg_splitk", 0, 0, bigfuse_bs), **kwargs
    )
    post_one, comb_one, layer_input_one = runner(
        inputs=inputs, tactic=("dg_nosplit", 0, 0, bigfuse_bs), **kwargs
    )
    torch.testing.assert_close(post_mix, post_one, rtol=0, atol=1e-4)
    torch.testing.assert_close(comb_mix, comb_one, rtol=0, atol=1e-4)
    torch.testing.assert_close(layer_input.float(), layer_input_one.float(), rtol=1e-2, atol=1e-2)

    post_ref, comb_ref, layer_input_ref = vanilla_pre_mapping(
        residual,
        data["fn"],
        data["hc_scale"],
        data["hc_base"],
        hc_mult,
        data["rms_eps"],
        data["hc_pre_eps"],
        data["hc_sinkhorn_eps"],
        data["hc_post_mult_value"],
        data["sinkhorn_repeat"],
    )
    if fuse_norm:
        li = layer_input_ref.float()
        inv_rms = torch.rsqrt(li.square().mean(-1, keepdim=True) + kwargs["norm_eps"])
        layer_input_ref = (li * inv_rms).bfloat16() * kwargs["norm_weight"]
    torch.testing.assert_close(post_mix.view_as(post_ref), post_ref, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(comb_mix.view_as(comb_ref), comb_ref, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(layer_input, layer_input_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("n", [64, 128, 4096, 8192])
@pytest.mark.parametrize("hidden_size", [7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_post_mapping(n: int, hidden_size: int, hc_mult: int):
    test_data = generate_post_data(
        n=n,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )

    test_module = mHC(mult=hc_mult, hidden_size=hidden_size, sinkhorn_iters=10)

    t = profile_fn(lambda: test_module.post_mapping(**test_data))
    total_us = sum_all_kernel_times(t)
    timing_stats[("post_mapping", n, hidden_size)]["cuda"] = total_us

    output_cuda = test_module.post_mapping(**test_data)
    output_ref = vanilla_post_mapping(**test_data)
    torch.testing.assert_close(output_ref, output_cuda, rtol=1e-2, atol=0.1)


@pytest.mark.parametrize("n", [1, 32, 128, 512, 4096, 8192])
@pytest.mark.parametrize("hidden_size", [4096])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_fused_hc(n: int, hidden_size: int, hc_mult: int):
    """Correctness test for mHC.fused_hc.

    fused_hc(x_prev, residual_prev, post_mix_prev, comb_mix_prev) must be
    numerically equivalent to:
        residual_cur = post_mapping(x_prev, residual_prev, post_mix_prev, comb_mix_prev)
        post_mix_cur, comb_mix_cur, layer_input_cur = pre_mapping(residual_cur)

    Uses two distinct mHC modules so that the 'prev' and 'cur' blocks have
    different weights — mirroring the real decoder layer boundary.
    """
    # Generate parameters for the 'current' mHC (consumed by pre_mapping part).
    pre_data = generate_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size)

    # Generate the incoming (residual_prev, x_prev, post_mix_prev, comb_mix_prev)
    # that the 'previous' block would have emitted.
    torch.random.manual_seed(7)
    device = "cuda"
    x_prev = torch.randn((n, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    residual_prev = (
        torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device) / hidden_size
    ).bfloat16()
    post_mix_prev = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1

    cur_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=pre_data["sinkhorn_repeat"],
        dtype=None,
        eps=pre_data["hc_pre_eps"],
        norm_eps=pre_data["rms_eps"],
        post_mult_value=pre_data["hc_post_mult_value"],
    ).cuda()
    cur_module.fn.copy_(pre_data["fn"])
    cur_module.scale.copy_(pre_data["hc_scale"])
    cur_module.base.copy_(pre_data["hc_base"])

    # --- fused_hc path ---
    (
        residual_cur_f,
        post_mix_cur_f,
        comb_mix_cur_f,
        layer_input_cur_f,
    ) = cur_module.fused_hc(x_prev, residual_prev, post_mix_prev, comb_mix_prev)

    # --- two-step reference (post_mapping then pre_mapping via the same module) ---
    residual_cur_ref = cur_module.post_mapping(x_prev, residual_prev, post_mix_prev, comb_mix_prev)
    post_mix_cur_ref, comb_mix_cur_ref, layer_input_cur_ref = cur_module.pre_mapping(
        residual_cur_ref
    )

    # Timing: fused_hc vs separate (post_mapping + pre_mapping).
    # Both paths sum every CUDA event's self_device_time_total via
    # torch.profiler and divide by the iteration count, so host-side gaps
    # between post_mapping and pre_mapping in the unfused path are excluded.
    def _unfused():
        residual_cur = cur_module.post_mapping(x_prev, residual_prev, post_mix_prev, comb_mix_prev)
        cur_module.pre_mapping(residual_cur)

    fused_us = profile_fn_total(
        lambda: cur_module.fused_hc(x_prev, residual_prev, post_mix_prev, comb_mix_prev)
    )
    unfused_us = profile_fn_total(_unfused)

    timing_stats[("fused_hc", n, hidden_size)]["cuda"] = fused_us
    timing_stats[("fused_hc", n, hidden_size)]["cuda_unfused"] = unfused_us
    speedup = (unfused_us / fused_us) if fused_us > 0 else 0.0
    print(
        f"[fused_hc benchmark] n={n} hidden={hidden_size}  "
        f"fused={fused_us:7.2f}us  unfused={unfused_us:7.2f}us  "
        f"speedup={speedup:.2f}x"
    )

    # fused_hc is a Python-level chain of the same kernels that pre_mapping and
    # post_mapping use (mhc_post_mapping then the bigfuse pre_mapping pipeline).
    # Tolerance matches the baseline post_mapping test (residuals are bf16).
    torch.testing.assert_close(residual_cur_ref, residual_cur_f, rtol=1e-2, atol=0.1)
    torch.testing.assert_close(post_mix_cur_ref, post_mix_cur_f, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(comb_mix_cur_ref, comb_mix_cur_f, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(layer_input_cur_ref, layer_input_cur_f, rtol=1e-3, atol=5e-3)


# Explicit backend coverage. The autotuner picks one tactic per M-bucket at
# warmup; to actually exercise every backend across CI we force each tactic.
# Tactic format mirrors MhcFusedHcRunner: (backend, tile_n, num_k_splits,
# bigfuse_bs, tile_m).
#
# FMA tactics intentionally sweep both ks>1 (cross-CTA atomicAdd into y_acc /
# r_acc) and tile_m>1 (Path F only; multi-token per CTA, which reshapes how
# the atomic accumulation buckets tokens). Keeping ks=1,tm=1 only would leave
# the cross-CTA atomic path uncovered.
_BACKEND_TACTICS_BY_M = {
    64: [
        ("fused_half_mma", 0, 8, 256, 1),
        ("fused_all_mma", 0, 1, 0, 1),
        ("fused_half_fma", 2, 2, 256, 1),  # FMA cross-CTA atomic (ks=2)
        ("fused_half_fma", 2, 4, 256, 1),  # FMA deeper cross-CTA atomic (ks=4)
        ("fused_all_fma", 2, 1, 0, 1),
        ("fused_all_fma", 2, 2, 0, 1),  # Path F ks=2 atomic
        ("fused_all_fma", 2, 1, 0, 2),  # Path F tile_m=2 (multi-token CTA)
    ],
    256: [
        ("fused_half_mma", 0, 4, 256, 1),
        ("fused_all_mma", 0, 1, 0, 1),
        ("fused_half_fma", 4, 1, 256, 1),
        ("fused_half_fma", 2, 2, 256, 1),  # ks=2 atomic
        ("fused_all_fma", 4, 1, 0, 1),
        ("fused_all_fma", 2, 2, 0, 1),  # Path F ks=2 atomic (tn=2 required for ks>1)
        ("fused_all_fma", 4, 1, 0, 2),  # Path F tile_m=2
    ],
    # fused_half_fma is intentionally omitted at M=2048: the runner guards the
    # FMA 2-kernel path to M <= 512 (it stops scaling past that M).
    2048: [
        ("fused_half_mma", 0, 2, 128, 1),
        ("fused_all_mma", 0, 1, 0, 1),
        ("fused_all_fma", 4, 1, 0, 1),
        ("fused_all_fma", 2, 2, 0, 1),  # Path F ks=2 atomic (tn=2 required for ks>1)
        ("fused_all_fma", 4, 1, 0, 4),  # Path F tile_m=4
    ],
}


def test_mhc_fused_hc_mma_tactic_filter_hidden_sizes():
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
        _FUSED_HC_HALF_MMA_KS,
        _fused_hc_mma_ks_supported,
    )

    supported_by_hidden_size = {
        hidden_size: {
            ks for ks in _FUSED_HC_HALF_MMA_KS if _fused_hc_mma_ks_supported(hidden_size, ks)
        }
        for hidden_size in (4096, 7168, 8192)
    }

    # Support reduces to `hidden % bf16_vec == 0` plus an even split, so any KS
    # dividing HIDDEN/BLOCK_K qualifies: h_tiles(4096) = 64 → divisors of 64;
    # h_tiles(7168) = 112 → divisors of 112. KS=53/106 are the two uneven
    # exceptions, admitted at H=7168 only. hidden=8192 is not in the
    # supported-hidden allowlist.
    assert supported_by_hidden_size[4096] == {1, 2, 4, 8, 16, 32, 64}
    assert supported_by_hidden_size[7168] == {1, 2, 4, 7, 8, 14, 16, 28, 53, 56, 106, 112}
    assert supported_by_hidden_size[8192] == set()


def test_mhc_fused_hc_single_wave_target_mma_ks():
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import _fused_hc_target_mma_ks

    expected = {32: 112, 64: 112, 128: 106, 256: 53, 8192: 8, 16384: 4}
    assert {
        m: _fused_hc_target_mma_ks(7168, m, sm_count=212, is_sm107=True) for m in expected
    } == expected

    # The selected split must fit the launch guard, otherwise get_valid_tactics
    # drops the MMA tactics and emits nothing at all for the shape.
    sm_count = 212
    for hidden_size in (4096, 7168):
        for m in range(64, 40000, 64):
            ks = _fused_hc_target_mma_ks(hidden_size, m, sm_count=sm_count, is_sm107=True)
            assert ((m + 63) // 64) * ks <= sm_count * 5, (hidden_size, m, ks)


def test_mhc_fused_hc_split_dg_tactics_without_mma(monkeypatch):
    """Without tcgen05, M > 32 also offers the unfused DeepGEMM boundary."""
    from tensorrt_llm._torch.autotuner import OptimizationProfile
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    monkeypatch.setattr(mhc_cuda, "_fused_hc_mma_supported", lambda: False)
    monkeypatch.setattr(mhc_cuda, "_get_dg_fn", lambda: object())
    # The inputs live on the CPU, so skip the device query of the small-M pinning check.
    monkeypatch.setattr(mhc_cuda, "_fused_hc_pins_small_m_half_fma", lambda device: False)
    runner = mhc_cuda.MhcFusedHcRunner(
        n=4,
        hidden_size=4096,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
    )

    def backends(num_tokens, **kwargs):
        inputs = [torch.empty((num_tokens, 4096), dtype=torch.bfloat16)]
        return {t[0] for t in runner.get_valid_tactics(inputs, OptimizationProfile(), **kwargs)}

    assert "split_dg" not in backends(32)
    assert "split_dg" in backends(64)
    assert "split_dg" in backends(64, pre_mix_ext=torch.empty(64, 4))
    # Token counts above the tuned buckets fall back to split_dg as well.
    assert mhc_cuda._get_fused_hc_fallback_tactic(4096, 32)[0] == "fused_half_fma"
    assert mhc_cuda._get_fused_hc_fallback_tactic(4096, 13312)[0] == "split_dg"


def test_mhc_fused_hc_uneven_splits_unreachable_off_sm107():
    """The uneven split counts must stay unselectable on non-SM107 devices."""
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import _fused_hc_target_mma_ks

    for hidden_size in (4096, 7168):
        for m in range(32, 33000, 32):
            assert _fused_hc_target_mma_ks(hidden_size, m) not in (53, 106)


@pytest.mark.parametrize("n", [128, 2048])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_mhc_fused_hc_fused_norm(n: int, hidden_size: int, hc_mult: int):
    """mHC.fused_hc with ``norm_weight`` must return layer_input already
    RMSNorm-normalized, matching ``rmsnorm(fused_hc(...)[3], norm_weight,
    norm_eps)`` within bf16 tolerance. The residual / post_mix / comb_mix
    outputs are independent of the norm fold-in and must match bit-identically
    across the two paths.
    """
    pre_data = generate_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size)

    torch.random.manual_seed(23)
    device = "cuda"
    x_prev = torch.randn((n, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    residual_prev = (
        torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device) / hidden_size
    ).bfloat16()
    post_mix_prev = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1

    cur_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=pre_data["sinkhorn_repeat"],
        dtype=None,
        eps=pre_data["hc_pre_eps"],
        norm_eps=pre_data["rms_eps"],
        post_mult_value=pre_data["hc_post_mult_value"],
    ).cuda()
    cur_module.fn.copy_(pre_data["fn"])
    cur_module.scale.copy_(pre_data["hc_scale"])
    cur_module.base.copy_(pre_data["hc_base"])

    # Unfused: fused_hc + separate RMSNorm.
    residual_u, post_mix_u, comb_mix_u, layer_input_u = cur_module.fused_hc(
        x_prev, residual_prev, post_mix_prev, comb_mix_prev
    )
    norm_weight = torch.randn(hidden_size, dtype=torch.bfloat16, device=device) * 0.1 + 1.0
    norm_eps = 1e-6
    li_fp32 = layer_input_u.to(torch.float32)
    inv_rms = torch.rsqrt(li_fp32.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    layer_input_ref = (li_fp32 * inv_rms).to(torch.bfloat16) * norm_weight

    # Fused: norm folded into layer_input epilogue.
    residual_f, post_mix_f, comb_mix_f, layer_input_f = cur_module.fused_hc(
        x_prev,
        residual_prev,
        post_mix_prev,
        comb_mix_prev,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )

    # Non-layer_input outputs are unaffected by the norm fold-in *semantically*;
    # bit-equality is not guaranteed because the kFuseNorm branch alters Phase 4
    # scheduling enough to perturb some Phase 3 reduction orderings by sub-ULP.
    # Match the unfused path within fp32 tolerance.
    torch.testing.assert_close(residual_u, residual_f, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(post_mix_u, post_mix_f, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(comb_mix_u, comb_mix_f, rtol=1e-3, atol=5e-3)
    # layer_input_f is bf16(rmsnorm(layer_input_u)); two-stage cast plus weight
    # multiply has the same precision profile as a bf16 RMSNorm op.
    torch.testing.assert_close(layer_input_ref, layer_input_f, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "n,hidden_size,tactic",
    [
        # Split counts outside {1, 2, 4, 8, 16} reach the runtime-split big-fuse reduction.
        (48, 7168, ("fused_half_mma", 0, 112, 512, 1)),
        (96, 7168, ("fused_half_mma", 0, 56, 512, 1)),
        (384, 7168, ("fused_half_mma", 0, 16, 512, 1)),
        (384, 7168, ("fused_all_mma", 0, 16, 0, 1)),
        (1536, 7168, ("fused_half_mma", 0, 4, 256, 1)),
        (256, 4096, ("fused_half_mma", 0, 32, 256, 1)),
        (256, 4096, ("fused_all_mma", 0, 8, 0, 1)),
        # Hidden 5120 (DeepSeek-V4.1-Flash): the ladder's 80/40/20 splits at M = 48/96/256.
        (48, 5120, ("fused_half_mma", 0, 80, 512, 1)),
        (96, 5120, ("fused_half_mma", 0, 40, 512, 1)),
        (256, 5120, ("fused_half_mma", 0, 20, 512, 1)),
        (256, 5120, ("fused_all_mma", 0, 20, 0, 1)),
        # num_k_splits == 0: the launcher's own split heuristic.
        (384, 7168, ("fused_half_mma", 0, 0, 0, 1)),
    ],
)
@pytest.mark.parametrize("fuse_norm", [False, True])
@skip_pre_blackwell
def test_mhc_fused_hc_mma_split_k_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    hidden_size: int,
    tactic: tuple[str, int, int, int, int],
    fuse_norm: bool,
) -> None:
    """Split-K MMA fused_hc writes every split and sums the splits in a fixed order.

    The inputs are at real scale, so the GEMM terms reach the outputs, and the split workspaces
    come back NaN-filled, so a split slot the producer leaves unwritten reaches them too.
    Repeated calls must agree bit for bit, and the outputs must match the same backend run with
    one split, which differs only in fp32 summation order: a missing or misplaced split moves
    post_mix / comb_mix far beyond that.
    """
    if not _mhc_fused_hc_mma_available():
        pytest.skip("TF32 MMA fused_hc backend not available")
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    alloc_scratch = mhc_cuda._alloc_fused_hc_scratch

    def nan_filled_scratch(*args: object, **kwargs: object) -> tuple[torch.Tensor, ...]:
        y_acc, r_acc, done_counter = alloc_scratch(*args, **kwargs)
        return y_acc.fill_(float("nan")), r_acc.fill_(float("nan")), done_counter

    monkeypatch.setattr(mhc_cuda, "_alloc_fused_hc_scratch", nan_filled_scratch)
    runner, inputs, norm = _make_real_scale_fused_hc_case(n, hidden_size, seed=7)
    kwargs = norm if fuse_norm else {}

    outputs = [
        runner(inputs=[t.clone() for t in inputs], tactic=tactic, **kwargs) for _ in range(4)
    ]
    assert all(torch.isfinite(t.float()).all() for t in outputs[0]), (
        f"tactic={tactic} n={n}: non-finite output (an unwritten split slot?)"
    )
    for repeat in outputs[1:]:
        for first, other in zip(outputs[0], repeat):
            assert torch.equal(first, other), (
                f"tactic={tactic} n={n}: outputs differ between identical calls"
            )

    backend, tile_n, _, bigfuse_bs, tile_m = tactic
    one_split = runner(
        inputs=[t.clone() for t in inputs],
        tactic=(backend, tile_n, 1, bigfuse_bs, tile_m),
        **kwargs,
    )
    residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur = outputs[0]
    # residual_cur comes from the post-mapping stage, which the split count does not touch.
    torch.testing.assert_close(residual_cur, one_split[0], rtol=0, atol=0)
    torch.testing.assert_close(post_mix_cur, one_split[1], rtol=0, atol=1e-4)
    torch.testing.assert_close(comb_mix_cur, one_split[2], rtol=0, atol=1e-4)
    torch.testing.assert_close(layer_input_cur.float(), one_split[3].float(), rtol=1e-2, atol=1e-2)


def test_mhc_ops_reject_short_split_workspaces() -> None:
    """The split-K ops check their workspaces and backend code before launching anything.

    Each split stores its own partial, so a workspace sized for one split must be rejected
    when more splits are requested instead of being read out of bounds.
    """
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import _fused_hc_call, mhc_big_fuse_cuda

    m, n, hidden = 8, 4, 4096
    mix = n * (2 + n)
    dev = "cuda"
    one_split_y = torch.zeros((m, mix), dtype=torch.float32, device=dev)
    one_split_r = torch.zeros((m,), dtype=torch.float32, device=dev)
    residual = torch.zeros((m, n, hidden), dtype=torch.bfloat16, device=dev)
    hc_scale = torch.ones((3,), dtype=torch.float32, device=dev)
    hc_base = torch.zeros((mix,), dtype=torch.float32, device=dev)
    post_mix = torch.empty((m, n), dtype=torch.float32, device=dev)
    comb_mix = torch.empty((m, n * n), dtype=torch.float32, device=dev)
    layer_input = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)

    with pytest.raises(RuntimeError, match="num_splits=7"):
        mhc_big_fuse_cuda(
            one_split_y,
            one_split_r,
            residual,
            hc_scale,
            hc_base,
            post_mix,
            comb_mix,
            layer_input,
            m,
            n * hidden,
            hidden,
            1e-6,
            1e-6,
            1e-6,
            1.0,
            20,
            num_splits=7,
        )

    x_prev = torch.zeros((m, hidden), dtype=torch.bfloat16, device=dev)
    post_mix_prev = torch.zeros((m, n), dtype=torch.float32, device=dev)
    comb_mix_prev = torch.zeros((m, n * n), dtype=torch.float32, device=dev)
    w = torch.zeros((mix, n * hidden), dtype=torch.float32, device=dev)
    residual_cur = torch.empty_like(residual)
    done_counter = torch.zeros((1,), dtype=torch.int32, device=dev)

    def fused_hc(backend_code: int, num_k_splits: int) -> None:
        _fused_hc_call(
            backend_code,
            2,
            num_k_splits,
            512,
            1,
            x_prev,
            residual,
            post_mix_prev,
            comb_mix_prev,
            w,
            hc_scale,
            hc_base,
            residual_cur,
            post_mix,
            comb_mix,
            layer_input,
            one_split_y,
            one_split_r,
            done_counter,
            m,
            hidden,
            n,
            1e-6,
            1e-6,
            1e-6,
            1.0,
            20,
        )

    with pytest.raises(RuntimeError, match="backend 1 with num_k_splits=4"):
        fused_hc(1, 4)
    with pytest.raises(RuntimeError, match="unknown backend code 4"):
        fused_hc(4, 1)


def _fused_hc_summation_key(tactic: tuple[str, int, int, int, int]) -> tuple[str, int, int]:
    """The tactic parameters that set a fused-HC call's floating-point summation order.

    The split count sets the K partition and the BigFuse block size the fused-norm reduction
    width; the tile width and the all-in-one FMA tokens-per-CTA only assign work to CTAs.
    """
    backend, _tile_n, num_k_splits, bigfuse_bs, _tile_m = tactic
    return (backend, num_k_splits, bigfuse_bs)


def _make_real_scale_fused_hc_case(
    n: int, hidden_size: int, seed: int
) -> tuple["MhcFusedHcRunner", list[torch.Tensor], dict[str, torch.Tensor | float]]:
    """Fused-HC inputs at real scale, with the fused next-layer RMSNorm the models use.

    The previous residual and the mHC weights come from ``generate_realistic_pre_data``. The
    GEMM terms are comparable to the logit bias here, so a change in summation order reaches
    the outputs instead of being rounded away.
    """
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner

    hc_mult = 4
    data = generate_realistic_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size, seed=seed)
    torch.random.manual_seed(seed + 1)
    device = "cuda"
    inputs = [
        torch.randn((n, hidden_size), device=device).bfloat16(),
        data["residual"],
        2.0 * torch.sigmoid(torch.randn((n, hc_mult), device=device)),
        torch.softmax(torch.randn((n, hc_mult, hc_mult), device=device), dim=-1),
        data["fn"].contiguous(),
        data["hc_scale"],
        data["hc_base"],
    ]
    norm = {
        "norm_weight": (1.0 + 0.1 * torch.randn((hidden_size,), device=device)).bfloat16(),
        "norm_eps": 1e-6,
    }
    runner = MhcFusedHcRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=data["rms_eps"],
        hc_pre_eps=data["hc_pre_eps"],
        hc_sinkhorn_eps=data["hc_sinkhorn_eps"],
        hc_post_mult_value=data["hc_post_mult_value"],
        sinkhorn_repeat=data["sinkhorn_repeat"],
    )
    return runner, inputs, norm


@pytest.mark.parametrize("n", [1, 6, 8, 16, 32])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
def test_mhc_fused_hc_small_m_fma_candidates_agree(n: int, hidden_size: int) -> None:
    """Small-M fused-HC candidates repeat bit for bit; only the summation-order parameters change bits.

    Covers every get_valid_tactics() candidate plus SM103's pinned half-FMA set. Candidates with
    the same backend, split count and BigFuse block size compute identical bits; in particular
    the pinned half-FMA candidates differ only in tile width, so whichever one wins the timing,
    the outputs are the same. Candidates that differ in one of those parameters may differ, and
    the autotuner still chooses among them (see the comment above _FUSED_HC_SMALL_M_HALF_FMA_BS).
    """
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import _fused_hc_small_m_half_fma_tactics

    runner, inputs, norm = _make_real_scale_fused_hc_case(n, hidden_size, seed=97 + n)
    pinned = _fused_hc_small_m_half_fma_tactics(n, 4, pinned=True)
    assert len({_fused_hc_summation_key(t) for t in pinned}) == 1, pinned
    tactics = list(dict.fromkeys(list(runner.get_valid_tactics(inputs, None)) + pinned))

    outputs = {}
    for tactic in tactics:
        first = [t.clone() for t in runner(inputs=inputs, tactic=tactic, **norm)]
        again = runner(inputs=inputs, tactic=tactic, **norm)
        assert all(torch.equal(a, b) for a, b in zip(first, again)), f"{tactic} not reproducible"
        outputs[tactic] = first

    groups = defaultdict(list)
    for tactic in tactics:
        groups[_fused_hc_summation_key(tactic)].append(tactic)
    for key, members in groups.items():
        for tactic in members[1:]:
            assert all(torch.equal(a, b) for a, b in zip(outputs[members[0]], outputs[tactic])), (
                f"{tactic} differs from {members[0]} although both sum in order {key}"
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", [(10, 3), (10, 0), (10, 7), (9, 0), (12, 0)])
@pytest.mark.parametrize("n", [1, 8, 32])
def test_mhc_fused_hc_small_m_half_fma_pin_is_sm103_only(
    monkeypatch: pytest.MonkeyPatch, arch: tuple[int, int], n: int
) -> None:
    """At M <= 32 SM103 offers exactly the pinned half-FMA candidates; other GPUs offer more.

    The device properties are faked, so the check runs on any machine for every architecture.
    """
    from types import SimpleNamespace

    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    props = SimpleNamespace(major=arch[0], minor=arch[1], multi_processor_count=148)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    monkeypatch.setattr(mhc_cuda, "_fused_hc_mma_supported", lambda: arch[0] == 10)
    runner = mhc_cuda.MhcFusedHcRunner(
        n=4,
        hidden_size=7168,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=20,
    )
    # get_valid_tactics reads only the token count and the device of the first input.
    inputs = [torch.empty((n, 7168), dtype=torch.bfloat16)]
    offered = {t for t in runner.get_valid_tactics(inputs, None) if t[0] == "fused_half_fma"}
    pinned = set(mhc_cuda._fused_hc_small_m_half_fma_tactics(n, 4, pinned=True))
    assert pinned
    if arch == (10, 3):
        assert offered == pinned
    else:
        assert pinned < offered


@pytest.mark.parametrize("n", list(_BACKEND_TACTICS_BY_M.keys()))
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
@skip_pre_blackwell
def test_mhc_fused_hc_backends(n: int, hidden_size: int, hc_mult: int):
    """Every wired fused_hc backend sees bit-identical input and is checked
    against one shared torch reference and one golden backend output.

    Paths D (fused_all_mma) and F (fused_all_fma) are single-kernel
    all-in-one variants; fused_half_mma (Path B) and fused_half_fma (Path E)
    are the 2-kernel baselines. Each is forced by calling
    MhcFusedHcRunner.forward directly with an explicit tactic, bypassing the
    autotuner.

    Path C (bigfuse tcgen05) is not covered: its kernel emits (D_next,
    sqr_sum_next, layer_input) as the layer-to-layer state carrier and does
    not produce post_mix_cur / comb_mix_cur, so it cannot be dropped in
    behind the current mhc_fused_hc API without a kernel-side modification
    that adds post_mix_out / comb_mix_out stores.
    """
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner

    pre_data = generate_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size)

    torch.random.manual_seed(13)
    device = "cuda"
    # Canonical input tensors — generated once, then deep-cloned per consumer
    # so the torch ref and each backend each get an independent byte-identical
    # copy. Protects the test from any hypothetical in-place mutation inside
    # a kernel launcher or a contiguous() call.
    x_prev_ref = torch.randn((n, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    residual_prev_ref = (
        torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device) / hidden_size
    ).bfloat16()
    post_mix_prev_ref = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev_ref = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1

    cur_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=pre_data["sinkhorn_repeat"],
        dtype=None,
        eps=pre_data["hc_pre_eps"],
        norm_eps=pre_data["rms_eps"],
        post_mult_value=pre_data["hc_post_mult_value"],
    ).cuda()
    cur_module.fn.copy_(pre_data["fn"])
    cur_module.scale.copy_(pre_data["hc_scale"])
    cur_module.base.copy_(pre_data["hc_base"])

    # Torch ground-truth — computed from clones so the ref path cannot
    # perturb the canonical input tensors either.
    residual_cur_ref = cur_module.post_mapping(
        x_prev_ref.clone(),
        residual_prev_ref.clone(),
        post_mix_prev_ref.clone(),
        comb_mix_prev_ref.clone(),
    )
    post_mix_ref, comb_mix_ref, layer_input_ref = cur_module.pre_mapping(residual_cur_ref.clone())

    runner = MhcFusedHcRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=pre_data["rms_eps"],
        hc_pre_eps=pre_data["hc_pre_eps"],
        hc_sinkhorn_eps=pre_data["hc_sinkhorn_eps"],
        hc_post_mult_value=pre_data["hc_post_mult_value"],
        sinkhorn_repeat=pre_data["sinkhorn_repeat"],
    )

    def make_runner_inputs():
        return [
            x_prev_ref.clone(),
            residual_prev_ref.reshape(n, hc_mult, hidden_size).clone().contiguous(),
            post_mix_prev_ref.reshape(n, hc_mult).clone().contiguous(),
            comb_mix_prev_ref.reshape(n, hc_mult, hc_mult).clone().contiguous(),
            cur_module.fn.detach().clone().contiguous(),
            cur_module.scale.detach().clone(),
            cur_module.base.detach().clone(),
        ]

    mma_available = _mhc_fused_hc_mma_available()
    tactics = [
        tactic
        for tactic in _BACKEND_TACTICS_BY_M[n]
        if mma_available or not tactic[0].endswith("_mma")
    ]

    tactic_outputs = {}
    for tactic in tactics:
        residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur = runner(
            inputs=make_runner_inputs(), tactic=tactic
        )
        tactic_outputs[tactic] = (
            residual_cur,
            post_mix_cur.view(n, hc_mult, 1),
            comb_mix_cur.view(n, hc_mult, hc_mult),
            layer_input_cur,
        )

    # Tolerances: bf16 has a 7-bit mantissa so 1 ulp ~ 7.8e-3. For outputs
    # near unit scale with fp32-accumulated reductions, rtol=1e-2 atol=1e-2
    # is the expected bf16 parity — tighter than test_mhc_post_mapping's
    # atol=0.1 which compared against a pure-bf16 vanilla reference.
    bf16_tol = dict(rtol=1e-2, atol=1e-2)
    fp32_tol = dict(rtol=1e-3, atol=5e-3)

    # (1) Every backend must match the torch reference.
    for tactic, (
        residual_cur,
        post_mix_cur,
        comb_mix_cur,
        layer_input_cur,
    ) in tactic_outputs.items():
        torch.testing.assert_close(
            residual_cur_ref,
            residual_cur,
            **bf16_tol,
            msg=f"[vs torch-ref] tactic={tactic} n={n} hidden={hidden_size} residual mismatch",
        )
        torch.testing.assert_close(
            post_mix_ref,
            post_mix_cur,
            **fp32_tol,
            msg=f"[vs torch-ref] tactic={tactic} n={n} hidden={hidden_size} post_mix mismatch",
        )
        torch.testing.assert_close(
            comb_mix_ref,
            comb_mix_cur,
            **fp32_tol,
            msg=f"[vs torch-ref] tactic={tactic} n={n} hidden={hidden_size} comb_mix mismatch",
        )
        torch.testing.assert_close(
            layer_input_ref,
            layer_input_cur,
            **bf16_tol,
            msg=f"[vs torch-ref] tactic={tactic} n={n} hidden={hidden_size} layer_input mismatch",
        )

    # (2) All backends must agree with one golden backend at the same tolerance
    # as vs the torch ref. Different backends vary only in tile shape and
    # reduction order, so cross-backend divergence would indicate a kernel
    # correctness bug rather than expected rounding drift.
    gold = next(
        (tactic for tactic in tactic_outputs if tactic[0] == "fused_half_mma"),
        next(iter(tactic_outputs)),
    )
    gr, gpm, gcm, gli = tactic_outputs[gold]
    for tactic, (
        residual_cur,
        post_mix_cur,
        comb_mix_cur,
        layer_input_cur,
    ) in tactic_outputs.items():
        if tactic == gold:
            continue
        torch.testing.assert_close(
            gr,
            residual_cur,
            **bf16_tol,
            msg=f"[vs {gold}] tactic={tactic} n={n} hidden={hidden_size} residual mismatch",
        )
        torch.testing.assert_close(
            gpm,
            post_mix_cur,
            **fp32_tol,
            msg=f"[vs {gold}] tactic={tactic} n={n} hidden={hidden_size} post_mix mismatch",
        )
        torch.testing.assert_close(
            gcm,
            comb_mix_cur,
            **fp32_tol,
            msg=f"[vs {gold}] tactic={tactic} n={n} hidden={hidden_size} comb_mix mismatch",
        )
        torch.testing.assert_close(
            gli,
            layer_input_cur,
            **bf16_tol,
            msg=f"[vs {gold}] tactic={tactic} n={n} hidden={hidden_size} layer_input mismatch",
        )


@pytest.mark.parametrize(
    "tactic",
    [
        pytest.param(("fused_half_mma", 0, 1, 256, 1), marks=skip_pre_blackwell),
        ("fused_half_fma", 2, 1, 256, 1),
        pytest.param(("fused_all_mma", 0, 1, 0, 1), marks=skip_pre_blackwell),
        ("fused_all_fma", 2, 1, 0, 1),
        ("split_dg", 0, 1, 256, 1),
        ("split_dg", 0, 16, 256, 1),
    ],
)
@pytest.mark.parametrize("hidden_size", [4096, 7168])
def test_mhc_fused_hc_realistic_scale_regression(tactic, hidden_size: int):
    """Real-scale mHC data catches fused_hc RMS normalization regressions."""
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner, _get_dg_fn

    if tactic[0].endswith("_mma") and not _mhc_fused_hc_mma_available():
        pytest.skip("mHC fused-HC MMA kernels require SM100 and BUILD_DEEP_GEMM=ON")
    if tactic[0] == "split_dg" and _get_dg_fn() is None:
        pytest.skip("split_dg needs DeepGEMM's TF32 hc_prenorm GEMM")

    n = 16
    hc_mult = 4
    pre_data = generate_realistic_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size)

    torch.random.manual_seed(17)
    device = "cuda"
    x_prev = torch.randn((n, hidden_size), dtype=torch.float, device=device).bfloat16()
    residual_prev = torch.randn(
        (n, hc_mult, hidden_size), dtype=torch.float, device=device
    ).bfloat16()
    post_mix_prev = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1

    cur_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=pre_data["sinkhorn_repeat"],
        dtype=None,
        eps=pre_data["hc_pre_eps"],
        norm_eps=pre_data["rms_eps"],
        post_mult_value=pre_data["hc_post_mult_value"],
    ).cuda()
    cur_module.fn.copy_(pre_data["fn"])
    cur_module.scale.copy_(pre_data["hc_scale"])
    cur_module.base.copy_(pre_data["hc_base"])

    residual_cur_ref = cur_module.post_mapping(x_prev, residual_prev, post_mix_prev, comb_mix_prev)
    post_mix_ref, comb_mix_ref, layer_input_ref = cur_module.pre_mapping(residual_cur_ref)

    runner = MhcFusedHcRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=pre_data["rms_eps"],
        hc_pre_eps=pre_data["hc_pre_eps"],
        hc_sinkhorn_eps=pre_data["hc_sinkhorn_eps"],
        hc_post_mult_value=pre_data["hc_post_mult_value"],
        sinkhorn_repeat=pre_data["sinkhorn_repeat"],
    )

    residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur = runner(
        inputs=[
            x_prev.contiguous(),
            residual_prev.contiguous(),
            post_mix_prev.view(n, hc_mult).contiguous(),
            comb_mix_prev.contiguous(),
            cur_module.fn.detach().contiguous(),
            cur_module.scale.detach().contiguous(),
            cur_module.base.detach().contiguous(),
        ],
        tactic=tactic,
    )

    torch.testing.assert_close(residual_cur_ref, residual_cur, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(post_mix_ref, post_mix_cur.view(n, hc_mult, 1), rtol=3e-3, atol=5e-3)
    torch.testing.assert_close(
        comb_mix_ref, comb_mix_cur.view(n, hc_mult, hc_mult), rtol=3e-3, atol=5e-3
    )
    torch.testing.assert_close(layer_input_ref, layer_input_cur, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("num_splits", [1, 16])
@pytest.mark.parametrize("num_tokens", [64, 1024])
def test_mhc_split_dg_lagged_matches_fma(num_tokens: int, num_splits: int):
    """With a lagged pre-mix, the DeepGEMM boundaries match the FMA ones."""
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
        MhcFusedHcRunner,
        MhcPreMappingRunner,
        _get_dg_fn,
    )

    if _get_dg_fn() is None:
        pytest.skip("split_dg needs DeepGEMM's TF32 hc_prenorm GEMM")

    hidden_size, hc_mult = 4096, 4
    pre_data = generate_realistic_pre_data(n=num_tokens, hc_mult=hc_mult, hidden_size=hidden_size)
    consts = dict(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=pre_data["rms_eps"],
        hc_pre_eps=pre_data["hc_pre_eps"],
        hc_sinkhorn_eps=pre_data["hc_sinkhorn_eps"],
        hc_post_mult_value=pre_data["hc_post_mult_value"],
        sinkhorn_repeat=pre_data["sinkhorn_repeat"],
    )
    torch.random.manual_seed(23)
    device = "cuda"
    x_prev = torch.randn((num_tokens, hidden_size), device=device).bfloat16()
    residual_prev = torch.randn((num_tokens, hc_mult, hidden_size), device=device).bfloat16()
    post_mix_prev = torch.randn((num_tokens, hc_mult), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev = (
        torch.randn((num_tokens, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1
    )
    pre_mix = torch.rand((num_tokens, hc_mult), dtype=torch.float32, device=device)
    w_t = pre_data["fn"].reshape(-1, hc_mult * hidden_size).contiguous()
    norm_weight = (torch.rand(hidden_size, device=device) + 0.5).bfloat16()
    kwargs = dict(pre_mix_ext=pre_mix, norm_weight=norm_weight, norm_eps=1e-6)
    names = ("post_mix", "comb_mix", "layer_input", "pre_mix_out")
    tols = (
        dict(rtol=3e-3, atol=5e-3),
        dict(rtol=3e-3, atol=5e-3),
        dict(rtol=1e-2, atol=2e-2),
        dict(rtol=3e-3, atol=5e-3),
    )

    fused = MhcFusedHcRunner(**consts)
    inputs = [
        x_prev,
        residual_prev,
        post_mix_prev,
        comb_mix_prev,
        w_t,
        pre_data["hc_scale"],
        pre_data["hc_base"],
    ]
    ref = fused(inputs=inputs, tactic=("fused_half_fma", 2, 1, 256, 1), **kwargs)
    out = fused(inputs=inputs, tactic=("split_dg", 0, num_splits, 256, 1), **kwargs)
    assert len(out) == len(ref) == 5
    torch.testing.assert_close(out[0], ref[0], rtol=1e-2, atol=2e-2)
    for name, tol, o, r in zip(names, tols, out[1:], ref[1:]):
        torch.testing.assert_close(o, r, **tol, msg=f"fused_hc {name} mismatch")

    pre_mapping = MhcPreMappingRunner(**consts)
    residual = ref[0]
    pre_inputs = [
        residual.view(num_tokens, hc_mult * hidden_size),
        w_t,
        residual,
        pre_data["hc_scale"],
        pre_data["hc_base"],
    ]
    dg_backend = "dg_splitk" if num_splits > 1 else "dg_nosplit"
    ref = pre_mapping(inputs=pre_inputs, tactic=("fma", 8, 1, 256), **kwargs)
    out = pre_mapping(inputs=pre_inputs, tactic=(dg_backend, 0, 0, 256), **kwargs)
    assert len(out) == len(ref) == 4
    for name, tol, o, r in zip(names, tols, out, ref):
        torch.testing.assert_close(o, r, **tol, msg=f"pre_mapping {name} mismatch")


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "num_k_splits"),
    [
        pytest.param(64, 4096, 1, id="single-split"),
        pytest.param(3200, 4096, 4, id="single-warp-no-tail"),
        pytest.param(64, 7168, 112, id="multi-warp-tail"),
    ],
)
@skip_pre_blackwell
def test_mhc_fused_all_mma_phase4_reload_is_coherent(
    num_tokens: int, hidden_size: int, num_k_splits: int
) -> None:
    """Exercise the all-MMA Phase-4 store/reload paths.

    The pre-fix kernel reloaded its just-stored output with ``__ldg``, which can
    observe stale data. Compared against the two-kernel half-MMA path, which has
    no same-kernel store/reload. The geometries cover, in order: the final
    TMA-store drain before single-CTA Phase 3, the single-warp/no-tail path, and
    an eight-warp token team with its named barrier plus the tail reload.
    """
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner

    if not _mhc_fused_hc_mma_available():
        pytest.skip("mHC fused-HC MMA kernels require SM100 and BUILD_DEEP_GEMM=ON")

    hc_mult = 4
    shape_n = hc_mult * (2 + hc_mult)
    eps = 1.0e-6

    torch.manual_seed(123 + num_tokens)
    device = torch.device("cuda")
    inputs = [
        torch.randn((num_tokens, hidden_size), device=device, dtype=torch.float32).bfloat16(),
        torch.randn(
            (num_tokens, hc_mult, hidden_size), device=device, dtype=torch.float32
        ).bfloat16(),
        torch.randn((num_tokens, hc_mult), device=device, dtype=torch.float32) * 0.1,
        torch.randn((num_tokens, hc_mult, hc_mult), device=device, dtype=torch.float32) * 0.1,
        (
            torch.randn((shape_n, hc_mult, hidden_size), device=device, dtype=torch.float32) * 0.05
        ).flatten(1, 2),
        torch.tensor([0.10, 0.10, 0.30], device=device, dtype=torch.float32),
        torch.randn((shape_n,), device=device, dtype=torch.float32) * 2.0,
    ]
    norm_weight = (
        1.0 + 0.02 * torch.randn((hidden_size,), device=device, dtype=torch.float32)
    ).bfloat16()

    runner = MhcFusedHcRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=eps,
        hc_pre_eps=eps,
        hc_sinkhorn_eps=eps,
        hc_post_mult_value=1.0,
        sinkhorn_repeat=20,
    )
    half_mma_tactic = ("fused_half_mma", 0, num_k_splits, 256, 1)
    all_mma_tactic = ("fused_all_mma", 0, num_k_splits, 0, 1)

    reference = tuple(
        output.clone()
        for output in runner(
            inputs=inputs,
            tactic=half_mma_tactic,
            norm_weight=norm_weight,
            norm_eps=eps,
        )
    )
    torch.cuda.synchronize()

    for repetition in range(5):
        actual = runner(
            inputs=inputs,
            tactic=all_mma_tactic,
            norm_weight=norm_weight,
            norm_eps=eps,
        )
        torch.cuda.synchronize()
        assert all(torch.isfinite(output).all() for output in actual), (
            f"non-finite fused_all_mma output at repetition {repetition}"
        )
        # residual_cur (output 0) uses the same FMA post-mapping path in both
        # tactics, independent of the GEMM tiling and split-K configuration,
        # so it is expected to remain bit-exact.
        torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], reference[1], rtol=3e-3, atol=5e-3)
        torch.testing.assert_close(actual[2], reference[2], rtol=3e-3, atol=5e-3)
        torch.testing.assert_close(actual[3], reference[3], rtol=1e-2, atol=4e-2)


@pytest.mark.parametrize("n", [128, 2048])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
@skip_pre_blackwell
def test_mhc_fused_hc_cuda_graph(n: int, hidden_size: int, hc_mult: int):
    """CUDA-graph capture/replay of mHC.fused_hc.

    The decoder uses fused_hc at every non-first layer boundary; the whole
    decoder is expected to be traced into a single CUDA graph. This test
    verifies that (a) fused_hc can be captured without host syncs, and
    (b) replay produces bit-exact results to eager.

    The runner is driven with an explicit ``num_k_splits=1`` tactic (Path B,
    fused_half_mma); test_mhc_fused_hc_cuda_graph_high_splitk_tactics covers
    replay of the split-K tactics.
    """
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner

    if not _mhc_fused_hc_mma_available():
        pytest.skip("mHC fused-HC MMA kernels require SM100 and BUILD_DEEP_GEMM=ON")

    pre_data = generate_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size)

    torch.random.manual_seed(11)
    device = "cuda"
    x_prev = torch.randn((n, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    residual_prev = (
        torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device) / hidden_size
    ).bfloat16()
    post_mix_prev = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1

    cur_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=pre_data["sinkhorn_repeat"],
        dtype=None,
        eps=pre_data["hc_pre_eps"],
        norm_eps=pre_data["rms_eps"],
        post_mult_value=pre_data["hc_post_mult_value"],
    ).cuda()
    cur_module.fn.copy_(pre_data["fn"])
    cur_module.scale.copy_(pre_data["hc_scale"])
    cur_module.base.copy_(pre_data["hc_base"])

    runner = MhcFusedHcRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=pre_data["rms_eps"],
        hc_pre_eps=pre_data["hc_pre_eps"],
        hc_sinkhorn_eps=pre_data["hc_sinkhorn_eps"],
        hc_post_mult_value=pre_data["hc_post_mult_value"],
        sinkhorn_repeat=pre_data["sinkhorn_repeat"],
    )
    # Pin tactic to Path B with num_k_splits=1. Tactic tuple matches
    # MhcFusedHcRunner.get_tactics().
    tactic = ("fused_half_mma", 0, 1, 128, 1)

    def _inputs():
        return [
            x_prev,
            residual_prev.reshape(n, hc_mult, hidden_size).contiguous(),
            post_mix_prev.reshape(n, hc_mult).contiguous(),
            comb_mix_prev.reshape(n, hc_mult, hc_mult).contiguous(),
            cur_module.fn,
            cur_module.scale,
            cur_module.base,
        ]

    # Clone the eager result into an immutable golden before warmup and graph
    # capture exercise additional allocations.
    eager_raw = runner(inputs=_inputs(), tactic=tactic)
    eager_out = tuple(t.clone() for t in eager_raw)

    # Warm up on a side stream — required for CUDA graph capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            runner(inputs=_inputs(), tactic=tactic)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Capture.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = runner(inputs=_inputs(), tactic=tactic)

    # Replay — outputs should update in place.
    g.replay()
    torch.cuda.synchronize()

    # Replay must be bit-exact against eager on all four outputs.
    for ge, ee, name in zip(
        graph_out, eager_out, ["residual", "post_mix", "comb_mix", "layer_input"]
    ):
        torch.testing.assert_close(
            ge, ee, rtol=0, atol=0, msg=f"fused_hc CUDA-graph mismatch in {name}"
        )

    # Mutate inputs in-place and replay; result should follow — proves the graph
    # is parameterised by input storage, not cached constants.
    x_prev.mul_(1.001)
    residual_prev.mul_(1.001)
    post_mix_prev.mul_(1.001)
    comb_mix_prev.mul_(1.001)
    eager_raw2 = runner(inputs=_inputs(), tactic=tactic)
    eager_out2 = tuple(t.clone() for t in eager_raw2)
    g.replay()
    torch.cuda.synchronize()
    for ge, ee, name in zip(
        graph_out, eager_out2, ["residual", "post_mix", "comb_mix", "layer_input"]
    ):
        torch.testing.assert_close(
            ge, ee, rtol=0, atol=0, msg=f"fused_hc CUDA-graph replay mismatch in {name}"
        )


def _make_fused_hc_runner_case(n: int, hidden_size: int, hc_mult: int, seed: int):
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import MhcFusedHcRunner

    pre_data = generate_pre_data(n=n, hc_mult=hc_mult, hidden_size=hidden_size)

    torch.random.manual_seed(seed)
    device = "cuda"
    x_prev = torch.randn((n, hidden_size), dtype=torch.bfloat16, device=device) / hidden_size
    residual_prev = (
        torch.randn((n, hc_mult, hidden_size), dtype=torch.float, device=device) / hidden_size
    ).bfloat16()
    post_mix_prev = torch.randn((n, hc_mult, 1), dtype=torch.float32, device=device) * 0.1
    comb_mix_prev = torch.randn((n, hc_mult, hc_mult), dtype=torch.float32, device=device) * 0.1

    cur_module = mHC(
        mult=hc_mult,
        hidden_size=hidden_size,
        sinkhorn_iters=pre_data["sinkhorn_repeat"],
        dtype=None,
        eps=pre_data["hc_pre_eps"],
        norm_eps=pre_data["rms_eps"],
        post_mult_value=pre_data["hc_post_mult_value"],
    ).cuda()
    cur_module.fn.copy_(pre_data["fn"])
    cur_module.scale.copy_(pre_data["hc_scale"])
    cur_module.base.copy_(pre_data["hc_base"])

    runner = MhcFusedHcRunner(
        n=hc_mult,
        hidden_size=hidden_size,
        rms_eps=pre_data["rms_eps"],
        hc_pre_eps=pre_data["hc_pre_eps"],
        hc_sinkhorn_eps=pre_data["hc_sinkhorn_eps"],
        hc_post_mult_value=pre_data["hc_post_mult_value"],
        sinkhorn_repeat=pre_data["sinkhorn_repeat"],
    )

    inputs = [
        x_prev,
        residual_prev.reshape(n, hc_mult, hidden_size).contiguous(),
        post_mix_prev.reshape(n, hc_mult).contiguous(),
        comb_mix_prev.reshape(n, hc_mult, hc_mult).contiguous(),
        cur_module.fn,
        cur_module.scale,
        cur_module.base,
    ]
    return runner, inputs


@pytest.mark.parametrize("num_tokens", [1, 129, 1024])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("lagged", [False, True])
@pytest.mark.parametrize(
    "deterministic_env", ["FORCE_DETERMINISTIC", "FORCE_MHC_KERNEL_DETERMINISTIC"]
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_mhc_fused_hc_force_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    hidden_size: int,
    fuse_norm: bool,
    lagged: bool,
    deterministic_env: str,
    deterministic: bool,
) -> None:
    """Deterministic dispatch must bypass autotuning and remain stable across graph replay."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    monkeypatch.setenv(deterministic_env, "1")
    runner, inputs = _make_fused_hc_runner_case(num_tokens, hidden_size, 4, seed=73)
    inputs[0].mul_(hidden_size)
    inputs[1].mul_(hidden_size)
    inputs[4].mul_(500)

    def unexpected_choose_one(*args: object, **kwargs: object) -> None:
        raise AssertionError("Deterministic mHC dispatch must bypass autotuning")

    monkeypatch.setattr(mhc_cuda.AutoTuner.get(), "choose_one", unexpected_choose_one)
    norm_weight = (
        torch.randn(hidden_size, dtype=torch.bfloat16, device="cuda") * 0.1 + 1
        if fuse_norm
        else None
    )

    pre_mix_ext = torch.rand(num_tokens, 4, device="cuda") if lagged else None

    def run(
        values: list[torch.Tensor], external_pre_mix: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        return mhc_cuda.mhc_fused_hc(
            *values,
            n=4,
            hidden_size=hidden_size,
            rms_eps=runner.rms_eps,
            hc_pre_eps=runner.hc_pre_eps,
            hc_sinkhorn_eps=runner.hc_sinkhorn_eps,
            hc_post_mult_value=runner.hc_post_mult_value,
            sinkhorn_repeat=runner.sinkhorn_repeat,
            norm_weight=norm_weight,
            norm_eps=1e-6,
            pre_mix_ext=external_pre_mix,
            deterministic=deterministic,
        )

    expected = tuple(t.clone() for t in run(inputs, pre_mix_ext))
    assert len(expected) == (5 if lagged else 4)
    for _ in range(10):
        for actual, reference in zip(run(inputs, pre_mix_ext), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    # Every row is independent: moving a row to a one-token decode shape
    # must not change the arithmetic selected by deterministic dispatch.
    row = num_tokens // 2
    single_inputs = [v[row : row + 1].clone() for v in inputs[:4]] + inputs[4:]
    single_pre_mix = pre_mix_ext[row : row + 1].clone() if pre_mix_ext is not None else None
    for actual, reference in zip(run(single_inputs, single_pre_mix), expected, strict=True):
        torch.testing.assert_close(actual, reference[row : row + 1], rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(inputs, pre_mix_ext)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(inputs, pre_mix_ext)
    graph.replay()
    for actual, reference in zip(captured, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "deterministic_env", ["FORCE_DETERMINISTIC", "FORCE_MHC_KERNEL_DETERMINISTIC"]
)
@pytest.mark.parametrize("num_rows", [1, 16, 17, 1024])
def test_mhc_pre_mapping_force_deterministic_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    deterministic_env: str,
    num_rows: int,
) -> None:
    """Deterministic mhc_pre_mapping_fused must bypass autotuning and pin one FMA+BigFuse tactic."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    monkeypatch.setenv(deterministic_env, "1")

    def unexpected_choose_one(*args: object, **kwargs: object) -> None:
        raise AssertionError("Deterministic mHC pre_mapping dispatch must bypass autotuning")

    seen: list[object] = []

    def fake_runner(*, inputs, tactic, **kwargs):
        seen.append(tactic)
        return ("ok",)

    monkeypatch.setattr(mhc_cuda.AutoTuner, "get", unexpected_choose_one)
    monkeypatch.setattr(mhc_cuda, "_get_pre_mapping_runner", lambda **kwargs: fake_runner)

    x = torch.zeros(num_rows, 16, dtype=torch.bfloat16)
    w_t = torch.zeros(24, 16, dtype=torch.float32)
    residual = torch.zeros(num_rows, 4, 4, dtype=torch.bfloat16)
    hc_scale = torch.ones(3, dtype=torch.float32)
    hc_base = torch.zeros(24, dtype=torch.float32)

    out = mhc_cuda.mhc_pre_mapping_fused(
        x,
        w_t,
        residual,
        n=4,
        hc_scale=hc_scale,
        hc_base=hc_base,
        hidden_size=4,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=4,
    )
    assert out == ("ok",)
    assert seen == [("fma", 6, 1, 256)]
    assert [mhc_cuda._pre_mapping_deterministic_tactic(n)[1] for n in (24, 8, 15, 10, 7)] == [
        6,
        4,
        3,
        2,
        1,
    ]
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    monkeypatch.setattr(mhc_lowm, "_device_supported", lambda: True)
    monkeypatch.setattr(mhc_lowm, "split_max_tokens", lambda mega_mhc=True: 16)
    assert not mhc_lowm.mhc_split_enabled(1, 4096, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "deterministic_env", ["FORCE_DETERMINISTIC", "FORCE_MHC_KERNEL_DETERMINISTIC"]
)
def test_mhc_pre_mapping_force_deterministic_row_independent(
    monkeypatch: pytest.MonkeyPatch, deterministic_env: str
) -> None:
    """Under either deterministic flag, row 0 of mhc_pre_mapping_fused is bitwise identical at M=1 and M=129."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    monkeypatch.setenv(deterministic_env, "1")

    torch.manual_seed(7)
    n, hidden = 4, 256
    n_out = n + n + n * n
    residual = torch.randn(129, n, hidden, device="cuda", dtype=torch.bfloat16)
    x = residual.reshape(129, n * hidden)
    w_t = torch.randn(n_out, n * hidden, device="cuda", dtype=torch.float32) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], device="cuda", dtype=torch.float32)
    hc_base = torch.randn(n_out, device="cuda", dtype=torch.float32) * 0.1

    out_full = mhc_cuda.mhc_pre_mapping_fused(
        x,
        w_t,
        residual,
        n=n,
        hc_scale=hc_scale,
        hc_base=hc_base,
        hidden_size=hidden,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=4,
    )
    out_one = mhc_cuda.mhc_pre_mapping_fused(
        x[:1].contiguous(),
        w_t,
        residual[:1].contiguous(),
        n=n,
        hc_scale=hc_scale,
        hc_base=hc_base,
        hidden_size=hidden,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=4,
    )
    for full_t, one_t in zip(out_full, out_one):
        torch.testing.assert_close(full_t[:1], one_t, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend,num_k_splits,tile_m,expected_shapes",
    [
        ("fused_half_mma", 56, 1, ((56, 129, 24), (56, 129), (1,))),
        # num_k_splits == 0: sized for the launcher's heuristic (16 splits at M <= 512 for half, 1 for all-in-one).
        ("fused_half_mma", 0, 1, ((16, 129, 24), (16, 129), (1,))),
        ("fused_half_fma", 4, 1, ((4, 129, 24), (4, 129), (1,))),
        ("fused_all_mma", 56, 1, ((56, 129, 24), (56, 129), (3,))),
        ("fused_all_mma", 0, 1, ((129, 24), (129,), (3,))),
        ("fused_all_fma", 2, 4, ((129, 24), (129,), (33,))),
    ],
)
def test_mhc_fused_hc_allocates_minimal_scratch(
    backend: str,
    num_k_splits: int,
    tile_m: int,
    expected_shapes: tuple[tuple[int, ...], ...],
) -> None:
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    alloc_scratch = mhc_cuda._alloc_fused_hc_scratch

    scratch = alloc_scratch(
        backend=backend,
        B=129,
        n=4,
        num_k_splits=num_k_splits,
        tile_m=tile_m,
        device=torch.device("cpu"),
    )

    assert tuple(tuple(tensor.shape) for tensor in scratch) == expected_shapes


@pytest.mark.parametrize(
    "B,expected_shapes",
    [
        (600, ((8, 600, 24), (8, 600), (1,))),
        (1500, ((4, 1500, 24), (4, 1500), (1,))),
        (3000, ((2, 3000, 24), (2, 3000), (1,))),
        (5000, ((5000, 24), (5000,), (1,))),
    ],
)
def test_mhc_fused_hc_mma_scratch_follows_split_heuristic(
    B: int, expected_shapes: tuple[tuple[int, ...], ...]
) -> None:
    """With num_k_splits=0 the half-MMA scratch holds one partial per heuristic split."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    scratch = mhc_cuda._alloc_fused_hc_scratch(
        backend="fused_half_mma",
        B=B,
        n=4,
        num_k_splits=0,
        tile_m=1,
        device=torch.device("cpu"),
    )

    assert tuple(tuple(tensor.shape) for tensor in scratch) == expected_shapes


def test_mhc_fused_hc_preserves_chained_inputs():
    """A fused-HC call must not overwrite state returned by the previous call."""
    runner, inputs = _make_fused_hc_runner_case(n=6, hidden_size=7168, hc_mult=4, seed=61)
    tactic = ("fused_half_fma", 2, 4, 512, 1)

    first_outputs = runner(inputs=inputs, tactic=tactic)
    chained_inputs = [
        inputs[0],
        first_outputs[0],
        first_outputs[1],
        first_outputs[2],
        *inputs[4:],
    ]
    saved_inputs = tuple(tensor.clone() for tensor in chained_inputs[1:4])

    second_outputs = runner(inputs=chained_inputs, tactic=tactic)

    for actual, expected, name in zip(
        chained_inputs[1:4],
        saved_inputs,
        ("residual", "post_mix", "comb_mix"),
    ):
        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
            msg=f"fused_hc mutated its {name} input",
        )

    reference_inputs = [inputs[0].clone(), *saved_inputs, *inputs[4:]]
    reference_outputs = runner(inputs=reference_inputs, tactic=tactic)
    for actual, expected, name, tolerance in zip(
        second_outputs,
        reference_outputs,
        ("residual", "post_mix", "comb_mix", "layer_input"),
        (1e-2, 5e-3, 5e-3, 1e-2),
    ):
        torch.testing.assert_close(
            actual,
            expected,
            rtol=tolerance,
            atol=tolerance,
            msg=f"chained fused_hc produced an incorrect {name}",
        )


def test_mhc_fused_hc_three_call_cuda_graph_replay():
    """An odd-length fused-HC chain must remain stable across graph replays."""
    runner, inputs = _make_fused_hc_runner_case(n=6, hidden_size=4096, hc_mult=4, seed=73)
    tactic = ("fused_half_fma", 2, 1, 512, 1)

    def run_chain():
        first = runner(inputs=inputs, tactic=tactic)
        second = runner(
            inputs=[inputs[0], first[0], first[1], first[2], *inputs[4:]],
            tactic=tactic,
        )
        return runner(
            inputs=[inputs[0], second[0], second[1], second[2], *inputs[4:]],
            tactic=tactic,
        )

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            run_chain()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outputs = run_chain()

    for scale in (1.0003, 1.0005, 1.0007):
        for tensor in inputs[:4]:
            tensor.mul_(scale)
        expected = tuple(tensor.clone() for tensor in run_chain())
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference, name in zip(
            graph_outputs,
            expected,
            ("residual", "post_mix", "comb_mix", "layer_input"),
        ):
            torch.testing.assert_close(
                actual,
                reference,
                rtol=0,
                atol=0,
                msg=f"three-call CUDA graph replay mismatch in {name}",
            )


def test_mhc_fused_hc_concurrent_streams() -> None:
    """Concurrent fused-HC calls on separate streams must remain independent."""
    runner, first_inputs = _make_fused_hc_runner_case(n=6, hidden_size=4096, hc_mult=4, seed=79)
    second_inputs = [tensor.clone() for tensor in first_inputs]
    for tensor in second_inputs[:4]:
        tensor.mul_(1.01)
    tactic = ("fused_half_fma", 2, 1, 512, 1)

    current_stream = torch.cuda.current_stream()
    first_stream = torch.cuda.Stream()
    second_stream = torch.cuda.Stream()
    first_stream.wait_stream(current_stream)
    second_stream.wait_stream(current_stream)

    with torch.cuda.stream(first_stream):
        first_outputs = runner(inputs=first_inputs, tactic=tactic)
    with torch.cuda.stream(second_stream):
        second_outputs = runner(inputs=second_inputs, tactic=tactic)

    current_stream.wait_stream(first_stream)
    current_stream.wait_stream(second_stream)
    torch.cuda.synchronize()

    first_reference = tuple(tensor.clone() for tensor in runner(inputs=first_inputs, tactic=tactic))
    second_reference = tuple(
        tensor.clone() for tensor in runner(inputs=second_inputs, tactic=tactic)
    )
    for actual_outputs, reference_outputs in (
        (first_outputs, first_reference),
        (second_outputs, second_reference),
    ):
        for actual, reference in zip(actual_outputs, reference_outputs):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def _assert_graph_replay_matches_eager(runner, inputs, tactic):
    runner(inputs=inputs, tactic=tactic)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = runner(inputs=inputs, tactic=tactic)
    graph.replay()
    torch.cuda.synchronize()

    for tensor in inputs[:4]:
        tensor.mul_(1.0007)

    eager_out = tuple(t.clone() for t in runner(inputs=inputs, tactic=tactic))
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()

    for actual, expected, name in zip(
        graph_out, eager_out, ("residual", "post_mix", "comb_mix", "layer_input")
    ):
        # Split-K partials are reduced in a fixed order, so a replay must
        # reproduce the eager result bit for bit.
        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
            msg=f"fused_hc CUDA-graph replay mismatch in {name}; tactic={tactic}",
        )


@pytest.mark.parametrize("n", [64, 128])
@pytest.mark.parametrize(
    "tactic",
    [
        ("fused_half_mma", 0, 64, 512, 1),
        ("fused_all_mma", 0, 64, 0, 1),
    ],
)
def test_mhc_fused_hc_cuda_graph_high_splitk_tactics(n: int, tactic):
    """Reduced autotune maps decode buckets to high-splitK MMA tactics.

    Unlike the ks=1 graph test above, this covers the actual M=64/128 PR
    autotune path where high split-K and CUDA graph replay are both active.
    """
    runner, inputs = _make_fused_hc_runner_case(n=n, hidden_size=4096, hc_mult=4, seed=41 + n)
    _assert_graph_replay_matches_eager(runner, inputs, tactic)


def test_mhc_fused_hc_cuda_graph_decode_buckets_then_prefill():
    """Capture reduced-autotune decode buckets, then run the large prefill path.

    The CI failure happened after CUDA graph warmup for decode buckets and on
    the subsequent M=8192 warmup. This test keeps that ordering local to
    fused_hc and covers both PR-selected M=8192 MMA tactics.
    """
    hidden_size = 4096
    hc_mult = 4

    for n in (128, 64):
        for tactic in (
            ("fused_half_mma", 0, 64, 512, 1),
            ("fused_all_mma", 0, 64, 0, 1),
        ):
            runner, inputs = _make_fused_hc_runner_case(
                n=n, hidden_size=hidden_size, hc_mult=hc_mult, seed=100 + n
            )
            _assert_graph_replay_matches_eager(runner, inputs, tactic)

    runner, inputs = _make_fused_hc_runner_case(
        n=8192, hidden_size=hidden_size, hc_mult=hc_mult, seed=8192
    )
    for tactic in (
        ("fused_half_mma", 0, 1, 128, 1),
        ("fused_half_mma", 0, 1, 256, 1),
        ("fused_all_mma", 0, 1, 0, 1),
    ):
        outputs = runner(inputs=inputs, tactic=tactic)
        torch.cuda.synchronize()
        for output in outputs:
            assert torch.isfinite(output.float()).all(), (
                f"non-finite fused_hc output; tactic={tactic}"
            )


@pytest.mark.parametrize("m", [64, 128, 4096, 8192])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("hc_mult", [4])
def test_hc_head(m: int, hidden_size: int, hc_mult: int):
    test_data = generate_head_data(
        m=m,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )

    test_module = HCHead(mult=hc_mult, hidden_size=hidden_size).cuda()
    test_module.fn.copy_(test_data["hc_fn"])
    test_module.scale.copy_(test_data["hc_scale"])
    test_module.base.copy_(test_data["hc_base"])

    t = profile_fn(lambda: test_module(test_data["x"]))
    total_us = sum_all_kernel_times(t)
    timing_stats[("hc_head", m, hidden_size)]["cuda"] = total_us

    output_cuda = test_module(test_data["x"])
    output_ref = vanilla_hc_head(
        test_data["x"],
        test_data["hc_fn"],
        test_data["hc_scale"],
        test_data["hc_base"],
        norm_eps=1e-6,
        eps=1e-6,
    )
    torch.testing.assert_close(output_ref, output_cuda, rtol=1e-2, atol=0.1)


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 lagged-``pre`` path
# ---------------------------------------------------------------------------
#
# V4 collapses the residual with the ``pre`` its own sublayer produced; V4.1 lags
# ``pre`` by one sublayer (``mHC.pre_mapping_lagged`` / ``fused_hc_lagged``).
# ``_reference_coeffs`` transcribes the checkpoint's ``hc_mixes`` +
# ``hc_split_sinkhorn`` with literal constants, so a module built with the wrong
# ``post_mult_value`` / ``norm_eps`` fails instead of moving the reference.
# Checks run on a small synthetic module and on the release layer-0 weights.

V41_HIDDEN_SIZE = 512
V41_HC_MULT = 4
V41_SINKHORN_ITERS = 20
V41_HC_EPS = 1e-6
# DeepSeek-V4.1-Flash text_config; the module defaults are 1e-6 / 1.0.
V41_RMS_NORM_EPS = 1e-20
V41_POST_MULT = 2.0

V41_RELEASE_CHECKPOINT = (
    Path(os.environ.get("LLM_MODELS_ROOT", "/code/llm-models")) / "DeepSeek-V4.1-Flash"
)
V41_REAL_HIDDEN_SIZE = 5120

requires_release_checkpoint = pytest.mark.skipif(
    not (V41_RELEASE_CHECKPOINT / "model.safetensors.index.json").is_file(),
    reason=f"release checkpoint not present at {V41_RELEASE_CHECKPOINT}",
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="mHC coefficients are compared against the CUDA kernels; requires a GPU",
)

# The FMA mixer kernel differs from the reference only by fp32 accumulation order
# over K = mult * hidden (observed <= 2.3e-5 on release weights); the torch
# fallback is bit-exact.
V41_KERNEL_TOL = dict(rtol=1e-4, atol=1e-4)
V41_FALLBACK_TOL = dict(rtol=1e-7, atol=1e-7)


def _reference_coeffs(
    x: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    mult: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference ``hc_mixes`` + ``hc_split_sinkhorn`` with the checkpoint's literal constants."""
    hc = mult
    eps = 1e-6

    flat = x.flatten(-2, -1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    mixes = torch.nn.functional.linear(flat, fn.float()) * rsqrt

    scale = scale.float()
    base = base.float()
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])

    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(20 - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre.unsqueeze(-1), post.unsqueeze(-1), comb


def _reference_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Reference ``hc_pre``: fp32 weighted sum over the ``mult`` axis, cast back."""
    return torch.sum(pre_mix.reshape(*x.shape[:-1], 1) * x.float(), dim=-2).to(x.dtype)


def _build_mhc(
    hidden_size: int = V41_HIDDEN_SIZE,
    seed: int = 0,
    single_pass: bool = False,
    sinkhorn_iters: int = V41_SINKHORN_ITERS,
) -> mHC:
    """An mHC with V4.1 hyperparameters and small, well-conditioned weights."""
    torch.manual_seed(seed)
    module = mHC(
        mult=V41_HC_MULT,
        hidden_size=hidden_size,
        sinkhorn_iters=sinkhorn_iters,
        dtype=torch.bfloat16,
        eps=V41_HC_EPS,
        norm_eps=V41_RMS_NORM_EPS,
        sinkhorn_eps=V41_HC_EPS,
        post_mult_value=V41_POST_MULT,
        single_pass_boundary=single_pass,
    ).cuda()
    with torch.no_grad():
        module.fn.copy_(torch.randn_like(module.fn) * 1e-3)
        module.base.copy_(torch.randn_like(module.base) * 0.1)
        module.scale.copy_(torch.randn_like(module.scale) * 0.1)
    module.post_load_weights()
    return module


def _load_release_hc_weights(layer: int, kind: str) -> dict[str, torch.Tensor]:
    """One layer's three mHC parameter tensors for ``kind`` in {attn, ffn}."""
    from safetensors import safe_open

    weight_map = json.loads((V41_RELEASE_CHECKPOINT / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    out = {}
    for suffix in ("fn", "base", "scale"):
        key = f"layers.{layer}.hc_{kind}_{suffix}"
        shard = V41_RELEASE_CHECKPOINT / weight_map[key]
        with safe_open(str(shard), framework="pt") as fh:
            out[suffix] = fh.get_tensor(key).cuda()
    return out


def _build_release_mhc(layer: int = 0, kind: str = "attn") -> mHC:
    module = mHC(
        mult=V41_HC_MULT,
        hidden_size=V41_REAL_HIDDEN_SIZE,
        sinkhorn_iters=V41_SINKHORN_ITERS,
        dtype=torch.bfloat16,
        eps=V41_HC_EPS,
        norm_eps=V41_RMS_NORM_EPS,
        sinkhorn_eps=V41_HC_EPS,
        post_mult_value=V41_POST_MULT,
    ).cuda()
    weights = _load_release_hc_weights(layer, kind)
    with torch.no_grad():
        module.fn.copy_(weights["fn"])
        module.base.copy_(weights["base"])
        module.scale.copy_(weights["scale"])
    return module


def _residual(num_tokens: int, hidden_size: int = V41_HIDDEN_SIZE, seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(
        (num_tokens, V41_HC_MULT, hidden_size), dtype=torch.float32, device="cuda"
    ).bfloat16()


def _coeffs_with(module: mHC, x: torch.Tensor, *, fma: bool):
    """Eager ``hc_coeffs`` with the FMA mixer GEMM kernel optionally forced off."""
    saved = hyper_connection.mhc_gemm_rms_fma_cuda
    if not fma:
        hyper_connection.mhc_gemm_rms_fma_cuda = None
    try:
        return module.hc_coeffs(x)
    finally:
        hyper_connection.mhc_gemm_rms_fma_cuda = saved


def _assert_bf16_within_one_ulp(actual: torch.Tensor, expected: torch.Tensor, what: str):
    """Per-element one-bf16-ULP comparison (fp32 accumulation cast to bf16 may differ by one ULP)."""
    actual_f = actual.float()
    expected_f = expected.float()
    assert torch.isfinite(actual_f).all() and torch.isfinite(expected_f).all(), (
        f"{what}: non-finite values detected in BF16 comparison"
    )
    exponent = torch.frexp(expected_f).exponent  # |x| in [2^(e-1), 2^e)
    ulp = torch.ldexp(torch.ones_like(expected_f), exponent - 8)
    diff = (actual_f - expected_f).abs()
    bad = int((diff > ulp).sum())
    assert bad == 0, (
        f"{what}: {bad}/{diff.numel()} elements differ by more than one bf16 ULP; "
        f"max abs diff {diff.max().item():.3e}"
    )


def _assert_coeffs_match_reference(module: mHC, x: torch.Tensor, what: str):
    """Both ``mixer_projection`` tactics against the reference."""
    flat = x.flatten(-2, -1).float()
    projection_ref = torch.nn.functional.linear(flat, module.fn.float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + V41_RMS_NORM_EPS
    )
    projection_error = (module.mixer_projection(x) - projection_ref).abs().max()
    assert projection_error < 1e-3 * projection_ref.abs().max(), what
    pre_ref, post_ref, comb_ref = _reference_coeffs(
        x, module.fn, module.base, module.scale, mult=module.mult, norm_eps=V41_RMS_NORM_EPS
    )

    for tactic, coeffs, tol in (
        ("fma kernel", _coeffs_with(module, x, fma=True), V41_KERNEL_TOL),
        ("torch fallback", _coeffs_with(module, x, fma=False), V41_FALLBACK_TOL),
    ):
        pre, post, comb = coeffs
        for name, got, ref in (
            ("pre", pre, pre_ref),
            ("post", post, post_ref),
            ("comb", comb, comb_ref),
        ):
            torch.testing.assert_close(got, ref, msg=f"{what} / {tactic} / {name}", **tol)

    # The Sinkhorn tail ends on a column normalize.
    columns = comb_ref.sum(dim=-2)
    torch.testing.assert_close(columns, torch.ones_like(columns), rtol=0, atol=1e-5)


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
def test_coeffs_match_reference_transcription(num_tokens: int):
    """All three coefficient sets, including ``pre``, and ``collapse`` against the reference."""
    module = _build_mhc()
    x = _residual(num_tokens)
    _assert_coeffs_match_reference(module, x, f"synthetic/{num_tokens}")
    pre_mix = torch.rand(num_tokens, V41_HC_MULT, 1, device=x.device) + 0.25
    torch.testing.assert_close(
        mHC.collapse(x, pre_mix), _reference_collapse(x, pre_mix), rtol=0, atol=0
    )


@skip_pre_blackwell
@requires_cuda
@requires_release_checkpoint
@pytest.mark.parametrize("kind", ["attn", "ffn"])
@pytest.mark.parametrize("num_tokens", [1, 32])
def test_coeffs_match_reference_on_release_weights(kind: str, num_tokens: int):
    """The same check at the release scale, on the release layer-0 weights.

    ``hidden_size`` 5120 makes the mixer projection a length-20480 fp32 dot
    product, and the real ``hc_*_fn`` weights are not the well-conditioned
    ``randn * 1e-3`` of the synthetic case. A transcription error that the
    512-wide synthetic case tolerates shows up here.
    """
    module = _build_release_mhc(0, kind)
    x = _residual(num_tokens, V41_REAL_HIDDEN_SIZE)
    _assert_coeffs_match_reference(module, x, f"release/layer0/{kind}/{num_tokens}")

    # `collapse` against the reference `hc_pre` at the same scale.
    torch.manual_seed(5)
    pre_mix = torch.rand(num_tokens, V41_HC_MULT, 1, device="cuda", dtype=torch.float32) + 0.25
    torch.testing.assert_close(
        mHC.collapse(x, pre_mix), _reference_collapse(x, pre_mix), rtol=0, atol=0
    )


@skip_pre_blackwell
@requires_cuda
@requires_release_checkpoint
def test_sinkhorn_asymmetry_and_iteration_count_on_release_weights():
    """The tail runs ``sinkhorn_iters - 1`` row/column pairs and ends on a column normalize.

    Only falsifiable on real weights; the synthetic ones converge for every variant.
    """
    module = _build_release_mhc(0, "attn")
    x = _residual(32, V41_REAL_HIDDEN_SIZE)
    comb = module.hc_coeffs(x)[2]

    columns = comb.sum(dim=-2)
    torch.testing.assert_close(columns, torch.ones_like(columns), rtol=0, atol=1e-5)
    assert (comb.sum(dim=-1) - 1).abs().max() > 1e-2, (
        "rows are unit-sum on release weights — the tail ended on a row normalize"
    )

    n = V41_HC_MULT
    raw = (
        module.mixer_projection(x).view(*x.shape[:-2], module.mix_hc)[..., 2 * n :]
        * module.scale[2]
        + module.base[2 * n :]
    ).unflatten(-1, (n, n))

    def tail(pairs: int, *, col_last: bool = True) -> torch.Tensor:
        c = raw.softmax(dim=-1) + V41_HC_EPS
        c = c / (c.sum(dim=-2, keepdim=True) + V41_HC_EPS)
        for _ in range(pairs):
            first, second = (-1, -2) if col_last else (-2, -1)
            c = c / (c.sum(dim=first, keepdim=True) + V41_HC_EPS)
            c = c / (c.sum(dim=second, keepdim=True) + V41_HC_EPS)
        return c

    # Not atol=0: the Triton kernel and eager torch round differently (~1 fp32 ULP).
    SEP = 1e-6
    torch.testing.assert_close(comb, tail(V41_SINKHORN_ITERS - 1), rtol=0, atol=SEP)
    for wrong, label in (
        (tail(V41_SINKHORN_ITERS - 2), "18 pairs"),
        (tail(V41_SINKHORN_ITERS), "20 pairs"),
        (tail(V41_SINKHORN_ITERS - 1, col_last=False), "row-last"),
        (raw.softmax(dim=-1) + V41_HC_EPS, "no normalize"),
    ):
        delta = (wrong - comb).abs().max().item()
        assert delta > 1e-3, f"{label} is indistinguishable ({delta:.3e}) — gate is blind"
        assert delta > 100 * SEP, (
            f"{label} ({delta:.3e}) is within 100x the match tolerance ({SEP:.0e}) — "
            f"loosening the tolerance any further would blind this gate"
        )


@skip_pre_blackwell
@requires_cuda
@requires_release_checkpoint
def test_post_mult_and_norm_eps_are_discriminated():
    """The module defaults (``post_mult_value=1.0``, ``norm_eps=1e-6``) must fail the reference."""
    weights = _load_release_hc_weights(0, "attn")

    def build(**overrides) -> mHC:
        kwargs = dict(
            mult=V41_HC_MULT,
            hidden_size=V41_REAL_HIDDEN_SIZE,
            sinkhorn_iters=V41_SINKHORN_ITERS,
            dtype=torch.bfloat16,
            eps=V41_HC_EPS,
            norm_eps=V41_RMS_NORM_EPS,
            sinkhorn_eps=V41_HC_EPS,
            post_mult_value=V41_POST_MULT,
        )
        kwargs.update(overrides)
        module = mHC(**kwargs).cuda()
        with torch.no_grad():
            module.fn.copy_(weights["fn"])
            module.base.copy_(weights["base"])
            module.scale.copy_(weights["scale"])
        return module

    x = _residual(32, V41_REAL_HIDDEN_SIZE)
    _, post_ref, _ = _reference_coeffs(
        x,
        weights["fn"],
        weights["base"],
        weights["scale"],
        mult=V41_HC_MULT,
        norm_eps=V41_RMS_NORM_EPS,
    )

    post_default = build(post_mult_value=1.0).hc_coeffs(x)[1]
    torch.testing.assert_close(post_default * 2.0, post_ref, **V41_KERNEL_TOL)
    assert (post_default - post_ref).abs().max() > 0.1, (
        "post_mult_value=1.0 agreed with the reference — the factor of 2 is not gated"
    )

    # eps only matters when the residual is small enough to set the RMS scale.
    tiny = (_residual(32, V41_REAL_HIDDEN_SIZE).float() * 1e-4).bfloat16()
    pre_tiny_ref = _reference_coeffs(
        tiny,
        weights["fn"],
        weights["base"],
        weights["scale"],
        mult=V41_HC_MULT,
        norm_eps=V41_RMS_NORM_EPS,
    )[0]
    torch.testing.assert_close(build().hc_coeffs(tiny)[0], pre_tiny_ref, **V41_KERNEL_TOL)
    pre_tiny_default = build(norm_eps=1e-6).hc_coeffs(tiny)[0]
    assert (pre_tiny_default - pre_tiny_ref).abs().max() > 1e-3, (
        "norm_eps=1e-6 agreed with the reference on a tiny residual — eps is not gated"
    )


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
def test_lagged_reduces_to_pre_mapping(num_tokens: int):
    """``pre_mix = pre_own`` reproduces the V4 ``pre_mapping``."""
    module = _build_mhc()
    x = _residual(num_tokens)

    post_ref, comb_ref, layer_input_ref = module.pre_mapping(x)
    pre_own, post_mix, comb_mix, _ = module.pre_mapping_lagged(x, torch.zeros_like(post_ref))
    _, _, _, layer_input = module.pre_mapping_lagged(x, pre_own)

    torch.testing.assert_close(post_mix, post_ref, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(comb_mix, comb_ref, rtol=1e-3, atol=5e-3)
    _assert_bf16_within_one_ulp(layer_input, layer_input_ref, "layer_input")


@skip_pre_blackwell
@requires_cuda
@requires_release_checkpoint
@pytest.mark.parametrize("kind", ["attn", "ffn"])
def test_lagged_reduces_to_pre_mapping_on_release_weights(kind: str):
    """Same as above on the release weights, fused kernels vs the unfused path."""
    module = _build_release_mhc(0, kind)
    x = _residual(32, V41_REAL_HIDDEN_SIZE)

    post_ref, comb_ref, layer_input_ref = module.pre_mapping(x)
    pre_own, post_mix, comb_mix, _ = module.pre_mapping_lagged(x, torch.zeros_like(post_ref))
    _, _, _, layer_input = module.pre_mapping_lagged(x, pre_own)

    torch.testing.assert_close(post_mix, post_ref, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(comb_mix, comb_ref, rtol=1e-3, atol=5e-3)
    _assert_bf16_within_one_ulp(layer_input, layer_input_ref, "layer_input")


@skip_pre_blackwell
@requires_cuda
def test_lagged_consumes_the_external_pre():
    """``layer_input`` must depend on the supplied ``pre_mix``, not on the own one."""
    module = _build_mhc()
    x = _residual(64)

    pre_own, _, _, own_collapse = module.pre_mapping_lagged(x, module.hc_coeffs(x)[0])
    foreign = pre_own.flip(-2) * 1.5
    _, _, _, foreign_collapse = module.pre_mapping_lagged(x, foreign)

    assert not torch.allclose(
        own_collapse.float(), foreign_collapse.float(), rtol=1e-2, atol=1e-2
    ), "layer_input ignored the external pre_mix — the lag would be a no-op"

    # And it is exactly the reference collapse under that foreign pre_mix.
    _assert_bf16_within_one_ulp(
        foreign_collapse, _reference_collapse(x, foreign), "foreign collapse"
    )


# Rows per rank of the delivered boundaries: mid and hi decode steps, a context forward.
_MID_ROWS, _HI_ROWS, _CTX_ROWS = 150, 1280, 32768


@skip_pre_blackwell
@requires_cuda
def test_hi768_sinkhorn_capture_isolation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    if module._boundary_weight is None:
        pytest.skip("requires the CuTe DSL mHC boundary")
    residual = _residual(768, module.hidden_size)
    x_prev = residual[:, 0, :].contiguous()
    pre, post, comb = module.hc_coeffs(residual)
    norm_w = torch.ones(module.hidden_size, dtype=torch.bfloat16, device=residual.device)
    expected_post = module.post_mapping(x_prev, residual, post, comb)
    with with_multi_stream(True):
        module.pre_mapping_lagged(residual, pre, norm_weight=norm_w)
    independent = torch.cuda.CUDAGraph()
    with torch.cuda.graph(independent), monkeypatch.context() as capture_patch:
        capture_patch.setattr(torch.cuda.Stream, "wait_stream", Mock(side_effect=AssertionError()))
        captured_post = module.post_mapping(x_prev, residual, post, comb)
    independent.replay()
    assert torch.equal(captured_post, expected_post)


@skip_pre_blackwell
@requires_cuda
# On SM100/SM103, (128, 5120) runs the single-pass CuTe DSL boundary, (384, 5120) its stream and
# finalize kernels and (1024, 1024) DeepGEMM's mega_mhc; the rest keep the in-tree kernels. At 5120
# the mid rows run the single-pass boundary on small tiles, the hi rows mega_mhc with fewer K splits
# than its default 16 (two waves of tasks instead of three), and the context rows mega_mhc too.
@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    [
        (1, V41_HIDDEN_SIZE),
        (17, V41_HIDDEN_SIZE),
        (128, V41_HIDDEN_SIZE),
        (128, V41_REAL_HIDDEN_SIZE),
        (384, V41_REAL_HIDDEN_SIZE),
        (1024, 1024),
        (_MID_ROWS, V41_REAL_HIDDEN_SIZE),
        (_HI_ROWS, V41_REAL_HIDDEN_SIZE),
        (_CTX_ROWS, V41_REAL_HIDDEN_SIZE),
    ],
)
def test_fused_hc_lagged_matches_eager_composition(
    num_tokens: int, hidden_size: int, monkeypatch: pytest.MonkeyPatch
):
    """``fused_hc_lagged`` == post update, coefficients, collapse with the external pre, RMSNorm;
    the delivered shapes also check their quantized outputs and graph replay bit for bit."""
    module_prev = _build_mhc(hidden_size, seed=0)
    module = _build_mhc(hidden_size, seed=2, single_pass=True)
    residual_prev = _residual(num_tokens, hidden_size, seed=1)
    x_prev = (_residual(num_tokens, hidden_size, seed=4)[:, 0, :]).contiguous()
    _, post_prev, comb_prev = module_prev.hc_coeffs(residual_prev)
    pre_ext = module_prev.hc_coeffs(_residual(num_tokens, hidden_size, seed=3))[0]
    torch.manual_seed(9)
    norm_w = (torch.rand(hidden_size, device="cuda") + 0.5).bfloat16()
    norm_eps = 1e-6

    residual_ref = module_prev.post_mapping(x_prev, residual_prev, post_prev, comb_prev)
    pre_ref, post_ref, comb_ref = module.hc_coeffs(residual_ref)
    li = mHC.collapse(residual_ref, pre_ext).float()
    li_ref = (
        li * torch.rsqrt(li.square().mean(-1, keepdim=True) + norm_eps) * norm_w.float()
    ).bfloat16()

    residual_cur, pre_cur, post_cur, comb_cur, layer_input = module.fused_hc_lagged(
        x_prev, residual_prev, post_prev, comb_prev, pre_ext, norm_weight=norm_w, norm_eps=norm_eps
    )
    _assert_bf16_within_one_ulp(residual_cur, residual_ref, "residual_cur")
    torch.testing.assert_close(pre_cur, pre_ref, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(post_cur, post_ref, rtol=1e-3, atol=3e-3)
    torch.testing.assert_close(comb_cur, comb_ref, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(layer_input.float(), li_ref.float(), rtol=2e-2, atol=2e-2)

    lagged = module.pre_mapping_lagged(residual_ref, pre_ext, norm_weight=norm_w, norm_eps=norm_eps)
    for got, ref in zip(lagged[:3], (pre_ref, post_ref, comb_ref)):
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(lagged[3].float(), li_ref.float(), rtol=2e-2, atol=2e-2)
    if hidden_size == V41_REAL_HIDDEN_SIZE and num_tokens in (_MID_ROWS, _HI_ROWS, _CTX_ROWS):
        args = (x_prev, residual_prev, post_prev, comb_prev, pre_ext)
        _check_delivered_boundary(module, args, norm_w, monkeypatch, ffn=num_tokens == _CTX_ROWS)


def _check_delivered_boundary(
    module: mHC, args: tuple, norm_w: torch.Tensor, monkeypatch: pytest.MonkeyPatch, ffn: bool
) -> None:
    """Bitwise checks of a delivered boundary: its MXFP8 ``layer_input`` (and with ``ffn`` its
    NVFP4 and FP8 1x128 copies) against the native quantizers and the plain outputs, a graph
    captured on its own stream, and for the single-pass boundary the full-tile kernel."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda
    from tensorrt_llm._utils import get_sm_version

    rows, hidden = args[1].shape[0], module.hidden_size
    kernel = hyper_connection._boundary_kernel(torch.device("cuda"), hidden)
    single_pass = rows < 1024
    if (
        kernel is None
        or module._boundary_weight is None
        or get_sm_version() not in (100, 103, 107)
        or mhc_cuda._get_mega_mhc() is None
    ):
        pytest.skip("the delivered boundaries need SM100/SM103/SM107, the CuTe DSL and mega_mhc")
    norm_w = norm_w.clone()
    if not single_pass:
        # All-zero blocks, tiny ones whose scales fall below DeepGEMM's 2^-22 floor, huge ones.
        for group, weight in enumerate((0.0, 2.0**-20, 2.0**-40, 3e-6, 1e4)):
            norm_w[32 * group : 32 * (group + 1)] = weight
    plain = module.fused_hc_lagged(*args, norm_weight=norm_w, norm_eps=1e-6)
    index = _mxfp8_scale_index(rows, hidden)

    def boundary():
        *outputs, (values, scales) = module.fused_hc_lagged(
            *args, norm_weight=norm_w, norm_eps=1e-6, mxfp8=True
        )
        # The single-pass boundary leaves the scales of the last tile's padding rows unwritten.
        scales = scales.view(-1)[index] if single_pass else scales.view(-1)
        return (*outputs, values.view(torch.uint8), scales)

    # As the pass graphs capture: on the stream that launched it eagerly, under multi-stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        eager = boundary()
        with with_multi_stream(True):
            boundary()
            with torch.cuda.graph(graph, stream=stream):
                captured = boundary()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(eager, plain):
        assert torch.equal(got, want)
    for got, want in zip(captured, eager):
        assert torch.equal(got, want)
    ref_values, ref_scales = torch.ops.trtllm.mxfp8_quantize(plain[4], True)
    assert torch.equal(eager[5], ref_values.view(torch.uint8))
    if single_pass:
        assert torch.equal(eager[6], ref_scales.view(-1)[index])
        monkeypatch.setattr(kernel, "TILES", (kernel.TILE,))
        for got, want in zip(boundary(), eager):
            assert torch.equal(got, want)
    else:
        assert torch.equal(eager[6], ref_scales.view(-1))
        token_scales = eager[6][index]
        assert (token_scales[:, 0] == 0).all() and (token_scales[:, 1:4] < 105).all()
    if not ffn:
        return
    # The FFN boundary of an NVFP4 MoE whose shared expert reads FP8 1x128 rows.
    scale = torch.tensor([336.0], device="cuda")
    ffn_input = module.fused_hc_lagged(
        *args, norm_weight=norm_w, norm_eps=1e-6, nvfp4_scale=scale, fp8_1x128=True
    )[4]
    assert torch.equal(ffn_input.unquantized_hidden_states, plain[4])
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(plain[4], scale, 16, False, False)
    assert torch.equal(ffn_input.fp4_tensor, ref_fp4)
    assert torch.equal(ffn_input.scaling_factor.flatten(), ref_sf.flatten())
    fp8, fp8_scale = ffn_input.fp8_1x128
    ref_fp8, ref_fp8_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(plain[4], False)
    assert torch.equal(fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert fp8_scale.shape == ref_fp8_scale.shape and fp8_scale.stride() == ref_fp8_scale.stride()
    assert torch.equal(fp8_scale.t().contiguous(), ref_fp8_scale.t().contiguous())


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize(
    "num_tokens,with_post", [(6, True), (150, True), (384, True), (2048, False)]
)
def test_stored_fp32_mixer_rounds_in_kernel_as_at_load(num_tokens: int, with_post: bool):
    """The boundary and coefficient kernels given the stored FP32 mixer (SM103's and SM107's prepared weight, a
    reordering of ``fn``) round it to TF32 themselves: every output equals the one from the mixer rounded at load,
    bit for bit."""
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    if module._boundary_weight is None:
        pytest.skip("the mHC boundary kernels need SM100/SM103/SM107 and the CuTe DSL")
    hidden = V41_REAL_HIDDEN_SIZE
    kernel = hyper_connection._boundary_kernel(torch.device("cuda"), hidden)
    stored = kernel.prepare_boundary_weight(module.fn, fp32=True)
    assert torch.equal(stored.flatten().sort().values, module.fn.detach().flatten().sort().values)
    if torch.cuda.get_device_capability() in ((10, 3), (10, 7)):
        assert torch.equal(module._boundary_weight, stored)
    rounded = kernel.prepare_boundary_weight(module.fn)
    residual_prev = _residual(num_tokens, hidden, seed=1)
    x_prev = _residual(num_tokens, hidden, seed=4)[:, 0, :].contiguous() if with_post else None
    pre_prev, post_prev, comb_prev = (
        t.reshape(num_tokens, -1).contiguous() for t in module.hc_coeffs(residual_prev)
    )
    norm_w = (torch.rand(hidden, device="cuda") + 0.5).bfloat16()

    def boundary(weight):
        return kernel.mhc_boundary(
            x_prev,
            residual_prev,
            post_prev if with_post else None,
            comb_prev if with_post else None,
            pre_prev,
            weight,
            module.scale,
            module.base,
            norm_w,
            module.norm_eps,
            module.eps,
            module.sinkhorn_eps,
            module.post_mult_value,
            1e-6,
            module.sinkhorn_iters,
        )

    for got, want in zip(boundary(stored), boundary(rounded)):
        assert (got is None and want is None) or torch.equal(got, want)
    if num_tokens > 1023:
        return
    counters = kernel.coefficient_counters(residual_prev.device)

    def coefficients(weight, wide):
        return kernel.mhc_coefficients(
            residual_prev,
            weight,
            module.scale,
            module.base,
            module.norm_eps,
            module.eps,
            module.sinkhorn_eps,
            module.post_mult_value,
            module.sinkhorn_iters,
            counters,
            wide=wide,
        )

    for wide in (False, True):
        for got, want in zip(coefficients(stored, wide), coefficients(rounded, wide)):
            assert torch.equal(got, want)


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize("num_tokens", [1280, 4096])
def test_tc_coefficients_on_the_exact_split_of_the_stored_mixer(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
):
    """SM103's tcgen05 coefficient kernels multiply an exact three-part BF16 split of the stored
    FP32 mixer: closer to FP32 math than the TF32 copy, and the module keeps them, so boundaries of
    1024-4096 rows still split."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc_v2 as v2

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("the tcgen05 coefficient kernels serve SM103")
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    kernel = hyper_connection._boundary_kernel(torch.device("cuda"), V41_REAL_HIDDEN_SIZE)
    exact = kernel.prepare_coefficient_weight_exact(module.fn)
    parts = exact[:72].double().view(3, 24, -1)
    torch.testing.assert_close(parts.sum(0), module.fn.double(), rtol=0, atol=0)
    assert not exact[72:].any()
    assert module.coefficient_kernel_ready(num_tokens) and module.tc_rows(num_tokens)
    assert torch.equal(module._tc_weight, exact)
    residual = _residual(num_tokens, V41_REAL_HIDDEN_SIZE, seed=3)
    counters = tc.coefficient_counters(residual.device)

    def coefficients(weight, kernel_cls):
        return tc.mhc_coefficients_tc(
            residual,
            weight,
            module.scale,
            module.base,
            module.norm_eps,
            module.eps,
            module.sinkhorn_eps,
            module.post_mult_value,
            module.sinkhorn_iters,
            counters,
            kernel_cls=kernel_cls,
        )

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    reference = _reference_coeffs(
        residual, module.fn, module.base, module.scale, mult=V41_HC_MULT, norm_eps=module.norm_eps
    )
    reference = [r.reshape(num_tokens, -1).double() for r in reference]

    def error(got):
        return sum((c.reshape(num_tokens, -1).double() - r).norm() for c, r in zip(got, reference))

    tf32 = kernel.prepare_coefficient_weight(module.fn)
    for kernel_cls in (tc.MhcCoefficientTcKernel, v2.MhcCoefficientTcV2Kernel):
        assert error(coefficients(exact, kernel_cls)) < error(coefficients(tf32, kernel_cls))
    got = module.lagged_coefficients(residual)
    assert error(got) < error(coefficients(tf32, tc.MhcCoefficientTcKernel))


@skip_pre_blackwell
@requires_cuda
def test_single_pass_boundary_weight_follows_weight_updates():
    """The single-pass boundary's prepared weight follows weight updates, in place."""
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    prepared = module._boundary_weight
    if prepared is None:
        pytest.skip("the single-pass mHC boundary needs SM100/SM103 and the CuTe DSL")
    residual_prev = _residual(17, V41_REAL_HIDDEN_SIZE, seed=1)
    x_prev = _residual(17, V41_REAL_HIDDEN_SIZE, seed=4)[:, 0, :].contiguous()
    pre_prev, post_prev, comb_prev = module.hc_coeffs(residual_prev)
    norm_w = torch.ones(V41_REAL_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)

    def assert_matches(reference: mHC):
        args = (x_prev, residual_prev, post_prev, comb_prev, pre_prev)
        got = module.fused_hc_lagged(*args, norm_weight=norm_w, norm_eps=1e-6)
        expected = reference.fused_hc_lagged(*args, norm_weight=norm_w, norm_eps=1e-6)
        assert torch.equal(got[0], expected[0])
        for a, b, atol in zip(got[1:4], expected[1:4], (2e-3, 3e-3, 5e-3)):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=atol)
        assert module._boundary_weight.data_ptr() == prepared.data_ptr()

    # Parameters overwritten in place, then the post-load hook (loading and weight updates).
    updated = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=3)
    with torch.no_grad():
        for name, param in updated.named_parameters():
            module.get_parameter(name).copy_(param)
    module.post_load_weights()
    assert_matches(updated)
    loaded = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=5)
    module.load_state_dict(loaded.state_dict())
    assert_matches(loaded)


def _tc_reference_coefficients(
    module: mHC, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # SM103's tcgen05 kernels multiply an exact split of the stored FP32 mixer.
    flat = residual.flatten(1).double()
    mixes = (flat @ module.fn.double().T) * torch.rsqrt(
        flat.square().mean(1, keepdim=True) + module.norm_eps
    )
    return module.split_sinkhorn(mixes)


@requires_cuda
def test_sm103_tc_prefill_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the last counter group and replay the prewarmed kernel."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("The larger TC counter buffer requires SM103")
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc

    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    # Use a distinct variant for a cold first run. In-process retries can reuse it.
    module = _build_mhc(
        V41_REAL_HIDDEN_SIZE, single_pass=True, sinkhorn_iters=V41_SINKHORN_ITERS + 2
    )
    monkeypatch.setattr(mhc_boundary, "prewarm", Mock(return_value=0))
    with monkeypatch.context() as failed:
        failed.setattr(tc, "coefficient_counters", Mock(side_effect=torch.OutOfMemoryError))
        with pytest.raises(torch.OutOfMemoryError):
            module.prewarm_boundary(32768)
    assert module._tc_weight is None
    # SM103's tcgen05 weight is the exact split of the stored mixer.
    compiled = tc.compiled(module.hidden_size, module.sinkhorn_iters, exact=True)
    with torch.inference_mode():
        assert module.prewarm_boundary(32768) == int(not compiled)
    assert module.prewarm_boundary(32768) == 0
    assert module._tc_weight.shape[0] == tc.N_EXACT
    assert module._use_tc_v2(2048)
    assert tc.compiled(module.hidden_size, module.sinkhorn_iters, exact=True)
    assert module.tc_rows(32768) and module.coefficient_kernel_ready(32768)
    assert not module.tc_rows(32769) and not module.coefficient_kernel_ready(32769)

    residual = _residual(32768, V41_REAL_HIDDEN_SIZE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Long-context prewarm compiles only the variable-row kernel.
        with monkeypatch.context() as cold:
            key = (tc.MhcCoefficientTcKernel, module.hidden_size, module.sinkhorn_iters, True)
            cold.setattr(tc, "_COMPILED", {key})
            assert module.coefficient_kernel_ready(2048)
            small = module.lagged_coefficients(residual[:2048])
        assert module.coefficient_kernel_ready(32768)
        actual = module.lagged_coefficients(residual)

    # Reload outside inference mode without changing the captured weight address.
    assert module._tc_weight is not None
    address = module._tc_weight.data_ptr()
    module.load_state_dict(_build_mhc(V41_REAL_HIDDEN_SIZE, seed=3).state_dict())
    assert module._tc_weight.data_ptr() == address
    graph.replay()
    for got, want in zip(small, actual, strict=True):
        torch.testing.assert_close(got, want[:2048], atol=0, rtol=0)
    # Compare every counter group with eager launches that use only the first 8192 rows.
    for start in range(0, 32768, 8192):
        chunk = slice(start, start + 8192)
        expected = module.lagged_coefficients(residual[chunk])
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got[chunk], want, atol=0, rtol=0)
    # Check the first expanded group, an interior row and the final counter group.
    rows = [8192, 8193, 16384, 32767]
    reference = _tc_reference_coefficients(module, residual[rows])
    for got, want in zip(actual, reference, strict=True):
        sample = got[rows].double()
        torch.testing.assert_close(sample, want.view_as(sample), rtol=1e-5, atol=1e-6)
    assert module._tc_counters is not None
    assert torch.count_nonzero(module._tc_counters).item() == 0


@skip_pre_blackwell
@requires_cuda
def test_prewarm_boundary_covers_every_eager_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """After ``prewarm_boundary``, eager lagged boundaries of every tile and of the stream path
    compile nothing."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary

    # The deterministic fallback skips the prewarm and these kernels alike.
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    # A Sinkhorn count no other test builds, so the prewarm itself compiles the tile kernels.
    sinkhorn_iters = V41_SINKHORN_ITERS + 1
    module = _build_mhc(
        V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True, sinkhorn_iters=sinkhorn_iters
    )
    if module._boundary_weight is None:
        pytest.skip("the single-pass mHC boundary needs SM100/SM103 and the CuTe DSL")
    module.prewarm_boundary(1023)
    sizes = (1, 98, 99, 126, 127, 147, 148, 168, 169, 196, 197, 1023)
    fp32 = module._boundary_weight.dtype == torch.float32
    assert all(
        mhc_boundary.compiled(V41_REAL_HIDDEN_SIZE, with_post, sinkhorn_iters, tokens, fp32=fp32)
        for tokens in sizes
        for with_post in (False, True)
    )
    compiled = set(mhc_boundary._COMPILED)
    norm_w = torch.ones(V41_REAL_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    for tokens in sizes:
        residual = _residual(tokens, V41_REAL_HIDDEN_SIZE, seed=1)
        x_prev = residual[:, 0, :].contiguous()
        pre, post, comb = module.hc_coeffs(residual)
        module.fused_hc_lagged(x_prev, residual, post, comb, pre, norm_weight=norm_w, norm_eps=1e-6)
        module.pre_mapping_lagged(residual, pre, norm_weight=norm_w, norm_eps=1e-6)
    assert mhc_boundary._COMPILED == compiled


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize(
    "deterministic_env", ["FORCE_DETERMINISTIC", "FORCE_MHC_KERNEL_DETERMINISTIC"]
)
def test_fused_hc_lagged_force_deterministic_row_independent(
    monkeypatch: pytest.MonkeyPatch, deterministic_env: str
):
    """Under either deterministic flag a row's lagged boundary is bitwise the same in a 1024-token
    batch and alone, whichever boundary kernels the device has."""
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    monkeypatch.setenv(deterministic_env, "1")
    hidden = V41_REAL_HIDDEN_SIZE
    module_prev = _build_mhc(hidden, seed=0)
    module = _build_mhc(hidden, seed=2, single_pass=True)
    residual_prev = _residual(1024, hidden, seed=1)
    x_prev = _residual(1024, hidden, seed=4)[:, 0, :].contiguous()
    _, post_prev, comb_prev = module_prev.hc_coeffs(residual_prev)
    pre_ext = module_prev.hc_coeffs(_residual(1024, hidden, seed=3))[0]
    norm_w = (torch.rand(hidden, device="cuda") + 0.5).bfloat16()
    args = (x_prev, residual_prev, post_prev, comb_prev, pre_ext)
    batch = module.fused_hc_lagged(*args, norm_weight=norm_w, norm_eps=1e-6)
    row = 517
    alone = module.fused_hc_lagged(
        *(t[row : row + 1].contiguous() for t in args), norm_weight=norm_w, norm_eps=1e-6
    )
    for got, want in zip(alone, batch, strict=True):
        assert torch.equal(got, want[row : row + 1])


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize("breakable", [False, True], ids=["ordinary", "breakable"])
def test_single_pass_boundary_side_stream_sinkhorn_cuda_graph(monkeypatch, breakable):
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        break_graph,
        enable_breakable_cuda_graph,
    )

    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    monkeypatch.setenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0")
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    if module._boundary_weight is None:
        pytest.skip("the single-pass mHC boundary needs SM100/SM103 and the CuTe DSL")
    num_tokens = 384  # The boundary's stream and finalize kernels.
    residual_prev = _residual(num_tokens, V41_REAL_HIDDEN_SIZE, seed=1)
    x_prev = _residual(num_tokens, V41_REAL_HIDDEN_SIZE, seed=4)[:, 0, :].contiguous()
    pre_prev, post_prev, comb_prev = module.hc_coeffs(residual_prev)
    norm_w = torch.ones(V41_REAL_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    sinkhorn_stream = torch.cuda.Stream()

    def boundary_then_post_mapping(cross_segment=False):
        residual, _, post, comb, layer_input, done = module.fused_hc_lagged(
            x_prev,
            residual_prev,
            post_prev,
            comb_prev,
            pre_prev,
            norm_weight=norm_w,
            norm_eps=1e-6,
            sinkhorn_stream=sinkhorn_stream,
            return_coeff_event=True,
        )
        assert (done is not None) == (torch.cuda.is_current_stream_capturing() and not breakable)
        if done is not None:
            torch.cuda.current_stream().wait_event(done)
        if cross_segment:
            break_graph()
        return comb, module.post_mapping(layer_input, residual, post, comb)

    expected = boundary_then_post_mapping()
    with with_multi_stream(True):
        boundary_then_post_mapping()
        if breakable:
            graph = BreakableCUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with enable_breakable_cuda_graph(), BreakableCUDAGraphCapture(graph, stream=stream):
                captured = boundary_then_post_mapping(cross_segment=True)
            assert graph.num_segments == 2
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = boundary_then_post_mapping()
    graph.replay()
    torch.cuda.synchronize()
    for replayed, eager in zip(captured, expected):
        assert torch.equal(replayed, eager)


def _mxfp8_scale_index(rows: int, hidden: int) -> torch.Tensor:
    """Indices of the token rows' scales in the 128x4 swizzled MXFP8 scale layout."""
    r = torch.arange(rows, device="cuda")[:, None]
    k = torch.arange(hidden // 32, device="cuda")[None, :]
    return r // 128 * (hidden // 128 * 512) + k // 4 * 512 + r % 32 * 16 + r % 128 // 32 * 4 + k % 4


@skip_pre_blackwell
@requires_cuda
def test_nvfp4_quantize_matches_fp4_quantize():
    """``nvfp4_quantize`` writes the bytes of ``fp4_quantize(x, s, 16, False, False)``, including
    16-element blocks of zeros, BF16 denormals, tiny and huge values."""
    kernel = hyper_connection._boundary_kernel(torch.device("cuda"), V41_REAL_HIDDEN_SIZE)
    if kernel is None:
        pytest.skip("the NVFP4 quantization kernel needs SM100/SM103 and the CuTe DSL")
    rows = 3
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, V41_REAL_HIDDEN_SIZE // 16, 16, generator=g, device="cuda")
    magnitudes = torch.tensor([0.0, 1e-39, 2.0**-120, 1e-30, 3e-5, 1.0, 448.0, 1e4], device="cuda")
    x *= magnitudes[torch.arange(x.shape[1], device="cuda") % len(magnitudes)].view(1, -1, 1)
    x = x.view(rows, V41_REAL_HIDDEN_SIZE).bfloat16()
    scale = torch.tensor([336.0], device="cuda")
    fp4, sf = kernel.nvfp4_quantize(x, scale)
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(x, scale, 16, False, False)
    assert torch.equal(fp4, ref_fp4)
    assert torch.equal(sf.flatten(), ref_sf.flatten())


@skip_pre_blackwell
@requires_cuda
def test_fused_hc_lagged_mega_mhc_cuda_graph_matches_eager():
    """Adjacent captured lagged boundaries match eager after input changes."""
    module_prev = _build_mhc(1024, seed=0)
    module = _build_mhc(1024, seed=2)
    residual_prev = _residual(1024, 1024, seed=1)
    x_prev = (_residual(1024, 1024, seed=4)[:, 0, :]).contiguous()
    _, post_prev, comb_prev = module_prev.hc_coeffs(residual_prev)
    pre_ext = module_prev.hc_coeffs(_residual(1024, 1024, seed=3))[0]
    norm_w = (torch.rand(1024, device="cuda") + 0.5).bfloat16()

    def boundary():
        return module.fused_hc_lagged(
            x_prev, residual_prev, post_prev, comb_prev, pre_ext, norm_weight=norm_w, norm_eps=1e-6
        )

    graph = torch.cuda.CUDAGraph()
    # Creates torch's default capture stream, which the eager launch then warms.
    capture = torch.cuda.graph(graph)
    eager = boundary()
    with capture:
        captured_first = boundary()
        captured_second = boundary()
    for phase in range(3):
        # Keep the captured addresses but change the values consumed by replay.
        x_prev.normal_().mul_(0.25 + phase * 0.1)
        residual_prev.normal_().mul_(0.5 + phase * 0.1)
        graph.replay()
        torch.cuda.synchronize()
        eager = boundary()
        torch.cuda.synchronize()
        for captured in (captured_first, captured_second):
            for replayed, expected in zip(captured, eager):
                assert torch.equal(replayed, expected)


@skip_pre_blackwell
@requires_cuda
def test_fused_hc_lagged_mega_mhc_capture_after_eager_launches_before_any_graph(monkeypatch):
    """A capture whose eager launches all ran before any CUDA graph existed takes mega_mhc."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    mega_mhc = mhc_cuda._get_mega_mhc()
    if mega_mhc is None:
        pytest.skip("needs DeepGEMM's mega_mhc")
    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() not in (100, 103, 107):
        pytest.skip("mhc_fused_hc takes mega_mhc on SM100, SM103 and SM107 only")
    # A process before its first graph: no capture stream, and no stream holds mega_mhc's barriers.
    monkeypatch.setattr(torch.cuda.graph, "default_capture_stream", None)
    monkeypatch.setattr(mhc_cuda, "_MEGA_MHC_CAPTURE_STREAMS", set())
    captured_launches = []

    def counting_mega_mhc(**kwargs):
        if torch.cuda.is_current_stream_capturing():
            captured_launches.append(kwargs["x"].shape)
        return mega_mhc(**kwargs)

    monkeypatch.setattr(mhc_cuda, "_get_mega_mhc", lambda: counting_mega_mhc)
    module_prev = _build_mhc(1024, seed=0)
    module = _build_mhc(1024, seed=2)
    residual_prev = _residual(1024, 1024, seed=1)
    x_prev = (_residual(1024, 1024, seed=4)[:, 0, :]).contiguous()
    _, post_prev, comb_prev = module_prev.hc_coeffs(residual_prev)
    pre_ext = module_prev.hc_coeffs(_residual(1024, 1024, seed=3))[0]
    norm_w = (torch.rand(1024, device="cuda") + 0.5).bfloat16()

    def boundary():
        return module.fused_hc_lagged(
            x_prev, residual_prev, post_prev, comb_prev, pre_ext, norm_weight=norm_w, norm_eps=1e-6
        )

    boundary()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = boundary()
    assert captured_launches, "the capture took the composition instead of mega_mhc"
    x_prev.normal_().mul_(0.25)
    residual_prev.normal_().mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    eager = boundary()
    torch.cuda.synchronize()
    for replayed, expected in zip(captured, eager):
        assert torch.equal(replayed, expected)


@skip_pre_blackwell
@requires_cuda
def test_fused_hc_lagged_deterministic_on_replicated_streams():
    """A replicated stream's boundary (DeepGEMM's mega_mhc below 1024 tokens on SM100/SM103, the
    composition elsewhere) repeats bitwise, so tensor-parallel replicas stay identical."""
    module = _build_mhc(1024, seed=2)
    module.replicated = True
    residual_prev = _residual(6, 1024, seed=1)
    x_prev = _residual(6, 1024, seed=4)[:, 0, :].contiguous()
    pre_prev, post_prev, comb_prev = module.hc_coeffs(residual_prev)
    norm_w = (torch.rand(1024, device="cuda") + 0.5).bfloat16()
    args = (x_prev, residual_prev, post_prev, comb_prev, pre_prev, norm_w, 1e-6)
    first = module.fused_hc_lagged(*args)
    for _ in range(3):
        for got, want in zip(module.fused_hc_lagged(*args), first):
            assert torch.equal(got, want)


# Split boundary for decode-sized M (mHC.split_hc_lagged, mhc_lowm.py).


def _split_inputs(m: int):
    hidden, mult = V41_REAL_HIDDEN_SIZE, V41_HC_MULT
    x = torch.randn(m, hidden, device="cuda").to(torch.bfloat16)
    res = torch.randn(m, mult, hidden, device="cuda").to(torch.bfloat16)
    post = 2 * torch.sigmoid(torch.randn(m, mult, device="cuda"))
    comb = torch.softmax(torch.randn(m, mult, mult, device="cuda"), -1)
    pre = torch.sigmoid(torch.randn(m, mult, device="cuda")) + 1e-6
    weight = (1 + 0.1 * torch.randn(hidden, device="cuda")).to(torch.bfloat16)
    return x, res, post, comb, pre, weight


@skip_pre_blackwell
@pytest.mark.parametrize("quant", [None, "mxfp8", "nvfp4"])
def test_post_collapse_norm(quant):
    """The critical half matches the production small-M fused boundary (residual bit-exact, the
    normalized output within one BF16 ulp of the RMS reduction order); its quantized copy is the
    native quantizer's, byte for byte."""
    import tensorrt_llm._torch.modules.mhc.mhc_cuda as mhc_cuda

    torch.manual_seed(0)
    m, hidden = 6, V41_REAL_HIDDEN_SIZE
    x, res, post, comb, pre, weight = _split_inputs(m)
    if quant is None:
        hc = _build_mhc(V41_REAL_HIDDEN_SIZE)
        runner = mhc_cuda._get_fused_hc_runner(
            V41_HC_MULT,
            hidden,
            V41_RMS_NORM_EPS,
            V41_HC_EPS,
            V41_HC_EPS,
            V41_POST_MULT,
            V41_SINKHORN_ITERS,
        )
        ref_res, _, _, ref_li, _ = runner.forward(
            [x, res, post, comb, hc.fn, hc.scale, hc.base],
            tactic=("fused_half_fma", 2, 1, 256, 1),
            norm_weight=weight,
            norm_eps=V41_RMS_NORM_EPS,
            pre_mix_ext=pre,
        )
        out_res, li = mhc_post_collapse_norm(x, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
        assert torch.equal(out_res, ref_res)
        _assert_bf16_within_one_ulp(li, ref_li, "layer_input")
        # Collapse-only (resolved residual): the residual passes through untouched.
        same_res, li = mhc_post_collapse_norm(
            None, ref_res, None, None, pre, weight, V41_RMS_NORM_EPS
        )
        assert same_res.data_ptr() == ref_res.data_ptr()
        _assert_bf16_within_one_ulp(li, ref_li, "collapse-only layer_input")
        return
    # Blocks of 32 norm-weight values across the FP8/FP4 ranges, zero and denormal outputs included.
    scales = torch.tensor([1.0, 0.0, 1e-38, 1e-30, 3e-5, 1e4], device="cuda")
    blocks = torch.arange(hidden // 32, device="cuda") % len(scales)
    weight = (weight.view(-1, 32).float() * scales[blocks, None]).to(torch.bfloat16).view(-1)
    args = (x, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    ref_res, ref_li = mhc_post_collapse_norm(*args)
    if quant == "mxfp8":
        out_res, li, (q, sf) = mhc_post_collapse_norm(*args, mxfp8=True)
        ref_q, ref_sf = torch.ops.trtllm.mxfp8_quantize(ref_li, True)
        index = _mxfp8_scale_index(m, hidden)
    else:
        scale = torch.tensor([37.25], device="cuda")
        out_res, li, (q, sf) = mhc_post_collapse_norm(*args, nvfp4_scale=scale)
        ref_q, ref_sf = torch.ops.trtllm.fp4_quantize(ref_li, scale, 16, False, False)
        index = torch.arange(m * hidden // 16, device="cuda")
    assert torch.equal(out_res, ref_res) and torch.equal(li, ref_li)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8).view(q.shape))
    assert torch.equal(sf[index], ref_sf.view(torch.uint8).reshape(-1)[index])


@pytest.mark.cpu_only
def test_plain_mxfp8_vector_selection(monkeypatch) -> None:
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    monkeypatch.setattr(mhc_lowm, "_sm_count", lambda: 152)
    monkeypatch.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: True)
    for rows in (608, 624, 768, 769, 912, 928):
        expected = 2 if rows in (624, 768, 912) else 4
        assert mhc_lowm._vectors(rows, 5120, allow_rms_reorder=True) == expected
        assert mhc_lowm._vectors(rows, 5120) == 4
    assert mhc_lowm._vectors(768, 4096, allow_rms_reorder=True) == 4
    monkeypatch.setattr(mhc_lowm, "_sm_count", lambda: 148)
    assert mhc_lowm._vectors(768, 5120, allow_rms_reorder=True) == 4
    monkeypatch.setattr(mhc_lowm, "_sm_count", lambda: 152)
    monkeypatch.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: False)
    assert mhc_lowm._vectors(768, 5120, allow_rms_reorder=True) == 4


@skip_pre_blackwell
@pytest.mark.parametrize("residual_after_wait", [False, True])
@pytest.mark.parametrize("rows", [637, 768, 1020, 1023, 2048])
def test_post_collapse_norm_staged4_is_bitwise(
    rows: int, residual_after_wait: bool, monkeypatch
) -> None:
    """On SM107 above three tokens per SM the critical half of a plain or (routed, shared) pair input stages its
    residual where faster, at either CTA bound: every output equals the unstaged kernel's, bit for bit."""
    from tensorrt_llm._torch.modules.mhc import mhc_lowm
    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() != 107:
        pytest.skip("the staged critical half runs on SM107")
    if rows <= 3 * mhc_lowm._sm_count():
        pytest.skip("at most three tokens per SM on this device")
    torch.manual_seed(rows)
    hidden = V41_REAL_HIDDEN_SIZE
    x, res, post, comb, pre, weight = _split_inputs(rows)
    pair = mhc_lowm.MoeSharedAdd(
        shared=x, routed=torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
    )
    scale = torch.tensor([37.25], device="cuda")
    eps = V41_RMS_NORM_EPS
    index = _mxfp8_scale_index(rows, hidden)
    compiled = mhc_lowm._compiled_post_collapse_norm
    staged = []

    def spy(*args, **kwargs):
        staged.append(kwargs.get("staged_ctas", 0))
        return compiled(*args, **kwargs)

    monkeypatch.setattr(mhc_lowm, "_compiled_post_collapse_norm", spy)

    def run():
        late = residual_after_wait
        plain = mhc_post_collapse_norm(
            x, res, post, comb, pre, weight, eps, residual_after_wait=late
        )
        res1, li1, (q1, sf1) = mhc_post_collapse_norm(
            x, res, post, comb, pre, weight, eps, mxfp8=True, residual_after_wait=late
        )
        res2, li2, (q2, sf2) = mhc_post_collapse_norm(
            x, res, post, comb, pre, weight, eps, nvfp4_scale=scale, residual_after_wait=late
        )
        res3, li3, (q3, sf3) = mhc_post_collapse_norm(
            pair, res, post, comb, pre, weight, eps, mxfp8=True, residual_after_wait=late
        )
        collapse = mhc_post_collapse_norm(None, res, None, None, pre, weight, eps)
        torch.cuda.synchronize()
        flat = [*plain, res1, li1, q1, sf1[index], res2, li2, q2, sf2]
        flat += [res3, li3, q3, sf3[index], *collapse]
        return [t.clone() for t in flat]

    assert mhc_lowm._staged4(rows, hidden) and mhc_lowm._vectors(rows, hidden) == 4
    got = run()
    assert any(staged)
    monkeypatch.setattr(mhc_lowm, "_staged4", lambda m, h: False)
    staged.clear()
    ref = run()
    assert not any(staged)
    for i, (a, b) in enumerate(zip(got, ref)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
            f"output {i} differs at {rows} rows"
        )


@skip_pre_blackwell
def test_post_collapse_norm_lossless_fold_bitwise() -> None:
    """Lossless ``MoeSharedAdd`` and BF16 ``MoeCombinePlane`` folds match ``finalize()`` bitwise
    across single- and multi-vector widths, preserve rounding/masking/alignment/liveness contracts,
    and replay bit-identically under CUDA graph capture."""
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import (
        MoeCombinePlane,
        MoeSharedAdd,
        _sm_count,
        _vectors,
    )

    torch.manual_seed(7)
    m, hidden, topk, num_experts = 768, V41_REAL_HIDDEN_SIZE, 6, 128
    m_v2 = _sm_count() + 64
    assert _vectors(m_v2, hidden) == 2
    assert _vectors(m, hidden) == 4

    x, res, post, comb, pre, weight = _split_inputs(m)
    plane_bf16 = torch.randn((m, topk, hidden), dtype=torch.bfloat16, device="cuda")
    idx = torch.randint(0, num_experts, (m, topk), dtype=torch.int32, device="cuda")
    idx[0::3, -1] = -1
    idx[1::3, 0] = num_experts
    scores_tensor = torch.rand((m, topk), dtype=torch.float32, device="cuda") + 0.1
    # Place NaN in invalid slots to verify both kernel and finalize() mask scores as well as terms.
    scores_tensor[0::3, -1] = float("nan")
    scores_tensor[1::3, 0] = float("nan")

    # 1. BF16 combine-plane bitwise parity at vectors=4 (int32 idx, scored/unscored, single/two-round).
    for single_round, use_scores in ((True, False), (False, False), (False, True)):
        plane = MoeCombinePlane(
            shared=x,
            combine_plane=plane_bf16,
            topk_idx=idx,
            topk_score=scores_tensor if use_scores else None,
            num_experts=num_experts,
            single_round=single_round,
        )
        assert plane.fold_spec(m, hidden, res.device) == (
            "bf16" if single_round else "bf16_two",
            topk,
            use_scores,
            num_experts,
            True,
            False,
        )
        out_res, out_li = mhc_post_collapse_norm(
            plane, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        ref_res, ref_li = mhc_post_collapse_norm(
            plane.finalize(), res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        assert torch.isfinite(out_res).all() and torch.isfinite(out_li).all()
        assert torch.equal(out_res, ref_res) and torch.equal(out_li, ref_li)

    # 2. Multi-vector (vectors=2) BF16 plane with int64 indices (MegaMoE SM100/SM103 dtype),
    #    unmasked (num_experts=0), and MoeSharedAdd (16B-misaligned + flat [m * hidden]).
    x2, res2, post2, comb2, pre2, weight2 = _split_inputs(m_v2)
    idx_i64 = idx[:m_v2].to(torch.int64).contiguous()
    scores2_valid = torch.rand((m_v2, topk), dtype=torch.float32, device="cuda") + 0.1
    for bf_idx, bf_ne, bf_sc in (
        (idx_i64, num_experts, scores_tensor[:m_v2].contiguous()),
        (idx[:m_v2].contiguous(), 0, scores2_valid),
        (None, 0, scores2_valid),
    ):
        bf_p = MoeCombinePlane(
            shared=x2,
            combine_plane=plane_bf16[:m_v2].contiguous(),
            topk_idx=bf_idx,
            topk_score=bf_sc,
            num_experts=bf_ne,
            single_round=False,
        )
        assert bf_p.fold_spec(m_v2, hidden, res2.device) == (
            "bf16_two",
            topk,
            True,
            bf_ne,
            bool(bf_ne > 0 and bf_idx is not None and bf_idx.dtype == torch.int32),
            False,
        )
        out_res, out_li = mhc_post_collapse_norm(
            bf_p, res2, post2, comb2, pre2, weight2, V41_RMS_NORM_EPS
        )
        ref_res, ref_li = mhc_post_collapse_norm(
            bf_p.finalize(), res2, post2, comb2, pre2, weight2, V41_RMS_NORM_EPS
        )
        assert torch.isfinite(out_res).all() and torch.isfinite(out_li).all()
        assert torch.equal(out_res, ref_res) and torch.equal(out_li, ref_li)

    routed_buf = torch.randn((m_v2 * hidden + 1,), dtype=torch.bfloat16, device="cuda")
    for routed_view in (
        routed_buf[1:].view(m_v2, hidden),
        routed_buf[1:],  # flat [m * hidden] shape
    ):
        sa = MoeSharedAdd(shared=x2, routed=routed_view)
        assert sa.routed.is_contiguous() and sa.routed.data_ptr() % 16 != 0
        sa_res, sa_li = mhc_post_collapse_norm(
            sa, res2, post2, comb2, pre2, weight2, V41_RMS_NORM_EPS
        )
        sa_ref_res, sa_ref_li = mhc_post_collapse_norm(
            sa.finalize(), res2, post2, comb2, pre2, weight2, V41_RMS_NORM_EPS
        )
        assert torch.equal(sa_res, sa_ref_res) and torch.equal(sa_li, sa_ref_li)

    # 3. Single-wave BF16 rounding (single vs two-round on aligned & misaligned views), shared-shape
    #    fallback, and stale workspace-epoch guard.
    m_small = 4
    xs, rs, ps, cs, prs, ws = _split_inputs(m_small)
    rs.zero_()
    ps.fill_(1.0)
    cs.zero_()
    xs.fill_(-1.0)
    bf16_buf = torch.empty((m_small * 2 * hidden + 1,), dtype=torch.bfloat16, device="cuda")
    for view, expect_fused in (
        (bf16_buf[: m_small * 2 * hidden].view(m_small, 2, hidden), True),
        (bf16_buf[1:].view(m_small, 2, hidden), False),
    ):
        view[:, 0, :].fill_(1.0)
        view[:, 1, :].fill_(2.0**-8)
        idx_s = torch.zeros((m_small, 2), dtype=torch.int32, device="cuda")
        for single_round, expected_val in ((False, 0.0), (True, 2.0**-8)):
            bf16_plane = MoeCombinePlane(
                shared=xs,
                combine_plane=view,
                topk_idx=idx_s,
                num_experts=num_experts,
                single_round=single_round,
            )
            assert (bf16_plane.fold_spec(m_small, hidden, rs.device) is not None) is expect_fused
            out_r, _ = mhc_post_collapse_norm(bf16_plane, rs, ps, cs, prs, ws, V41_RMS_NORM_EPS)
            assert torch.equal(out_r, torch.full_like(out_r, expected_val))

    stale_flag = [True]
    guarded_plane = MoeCombinePlane(
        shared=xs,
        combine_plane=bf16_buf[: m_small * 2 * hidden].view(m_small, 2, hidden),
        topk_idx=torch.zeros((m_small, 2), dtype=torch.int32, device="cuda"),
        num_experts=num_experts,
        is_live=lambda: stale_flag[0],
    )
    assert guarded_plane.fold_spec(m_small, hidden // 2, rs.device) is None
    stale_flag[0] = False
    with pytest.raises(RuntimeError, match="overwritten"):
        guarded_plane.fold_spec(m_small, hidden, rs.device)
    with pytest.raises(RuntimeError, match="overwritten"):
        guarded_plane.finalize()

    # 4. CUDA graph capture/replay of BF16 MoeCombinePlane (M=768, vectors=4) and MoeSharedAdd.
    plane_cg = MoeCombinePlane(
        shared=x,
        combine_plane=plane_bf16,
        topk_idx=idx,
        topk_score=scores_tensor,
        num_experts=num_experts,
        single_round=False,
    )
    sa_cg = MoeSharedAdd(shared=x, routed=plane_bf16[:, 0, :].contiguous())
    eager_p_res, eager_p_li = mhc_post_collapse_norm(
        plane_cg, res, post, comb, pre, weight, V41_RMS_NORM_EPS
    )
    eager_s_res, eager_s_li = mhc_post_collapse_norm(
        sa_cg, res, post, comb, pre, weight, V41_RMS_NORM_EPS
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mhc_post_collapse_norm(plane_cg, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
        mhc_post_collapse_norm(sa_cg, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_p_res, cg_p_li = mhc_post_collapse_norm(
            plane_cg, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        cg_s_res, cg_s_li = mhc_post_collapse_norm(
            sa_cg, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_p_res, eager_p_res) and torch.equal(cg_p_li, eager_p_li)
    assert torch.equal(cg_s_res, eager_s_res) and torch.equal(cg_s_li, eager_s_li)

    # 5. Live-row-bounded shared term (fused shared expert with padding-row drop): select rather
    #    than multiply so NaN bytes past live_rows_at(word, rows) never leak, across fused
    #    single/multi-vector kernels, misaligned finalize() fallback, and CUDA graph replays with
    #    mutating LiveRowWord values.
    from tensorrt_llm._torch.moe import live_rows

    word = live_rows.LiveRowWord()
    word_t = word.tensor(res.device)
    for m_lr, lr_inputs in (
        (m_small, (xs, rs, ps, cs, prs, ws)),
        (m_v2, (x2, res2, post2, comb2, pre2, weight2)),
        (m, (x, res, post, comb, pre, weight)),
    ):
        x_lr, r_lr, p_lr, c_lr, pr_lr, w_lr = lr_inputs
        x_nan = x_lr.clone()
        # Drop trailing rows via encode(1, 2) when even, else keep all via non-divisible encode(1, 3).
        w_val = live_rows.encode(1, 2) if m_lr % 2 == 0 else live_rows.encode(1, 3)
        live_cnt = live_rows.live_row_count(w_val, m_lr)
        word.write(w_val)
        if live_cnt < m_lr:
            x_nan[live_cnt:].fill_(float("nan"))
        p_view = plane_bf16[:m_lr].contiguous()
        i_view = idx[:m_lr].contiguous()
        s_view = scores_tensor[:m_lr].contiguous()
        for single_round in (True, False):
            lr_plane = MoeCombinePlane(
                shared=x_nan,
                combine_plane=p_view,
                topk_idx=i_view,
                topk_score=s_view,
                num_experts=num_experts,
                single_round=single_round,
                shared_live_row_word=word_t,
                shared_live_rows=m_lr,
            )
            assert lr_plane.fold_spec(m_lr, hidden, r_lr.device) == (
                "bf16" if single_round else "bf16_two",
                topk,
                True,
                num_experts,
                True,
                True,
            )
            mat = lr_plane.finalize()
            assert torch.isfinite(mat).all()
            out_r, out_l = mhc_post_collapse_norm(
                lr_plane, r_lr, p_lr, c_lr, pr_lr, w_lr, V41_RMS_NORM_EPS
            )
            ref_r, ref_l = mhc_post_collapse_norm(
                mat, r_lr, p_lr, c_lr, pr_lr, w_lr, V41_RMS_NORM_EPS
            )
            assert torch.equal(out_r, ref_r) and torch.equal(out_l, ref_l)
            # Manual unmasked reference with dropped shared rows excluded.
            x_zero_dropped = x_lr.clone()
            if live_cnt < m_lr:
                x_zero_dropped[live_cnt:].zero_()
            routed_only = MoeCombinePlane(
                shared=torch.zeros_like(x_zero_dropped),
                combine_plane=p_view,
                topk_idx=i_view,
                topk_score=s_view,
                num_experts=num_experts,
                single_round=single_round,
            ).finalize()
            full_ref = MoeCombinePlane(
                shared=x_zero_dropped,
                combine_plane=p_view,
                topk_idx=i_view,
                topk_score=s_view,
                num_experts=num_experts,
                single_round=single_round,
            ).finalize()
            expected_mat = full_ref.clone()
            if live_cnt < m_lr:
                expected_mat[live_cnt:] = routed_only[live_cnt:]
            assert torch.equal(mat, expected_mat)

    # Validation failures on shared_live_row_word / shared_live_rows fall back cleanly.
    bad_word_plane = MoeCombinePlane(
        shared=x,
        combine_plane=plane_bf16,
        topk_idx=idx,
        num_experts=num_experts,
        single_round=True,
        shared_live_row_word=torch.ones((1,), dtype=torch.int64, device="cuda"),
        shared_live_rows=m,
    )
    assert bad_word_plane.fold_spec(m, hidden, res.device) is None
    bad_rows_plane = MoeCombinePlane(
        shared=x,
        combine_plane=plane_bf16,
        topk_idx=idx,
        num_experts=num_experts,
        single_round=True,
        shared_live_row_word=word_t,
        shared_live_rows=-1,
    )
    assert bad_rows_plane.fold_spec(m, hidden, res.device) is None

    # CUDA graph replay of both fused live-row fold and misaligned finalize() fallback across
    # mutating LiveRowWord values (ALL_ROWS, partial drop, non-divisible, NO_ROWS).
    mis_buf = torch.empty((m * topk * hidden + 1,), dtype=torch.bfloat16, device="cuda")
    mis_plane_view = mis_buf[1:].view(m, topk, hidden)
    mis_plane_view.copy_(plane_bf16)
    x_live_cg = x.clone()
    lr_cg_plane = MoeCombinePlane(
        shared=x_live_cg,
        combine_plane=plane_bf16,
        topk_idx=idx,
        topk_score=scores_tensor,
        num_experts=num_experts,
        single_round=True,
        shared_live_row_word=word_t,
        shared_live_rows=m,
    )
    lr_cg_mis = MoeCombinePlane(
        shared=x_live_cg,
        combine_plane=mis_plane_view,
        topk_idx=idx,
        topk_score=scores_tensor,
        num_experts=num_experts,
        single_round=True,
        shared_live_row_word=word_t,
        shared_live_rows=m,
    )
    assert lr_cg_mis.fold_spec(m, hidden, res.device) is None
    word.write(live_rows.ALL_ROWS)
    # Warm up both fused kernel and finalize() graph allocations outside capture.
    with torch.cuda.stream(stream):
        mhc_post_collapse_norm(lr_cg_plane, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
        mhc_post_collapse_norm(lr_cg_mis, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    torch.cuda.current_stream().wait_stream(stream)
    lr_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(lr_graph):
        cg_lr_res, cg_lr_li = mhc_post_collapse_norm(
            lr_cg_plane, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        cg_mis_res, cg_mis_li = mhc_post_collapse_norm(
            lr_cg_mis, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
    for w_val in (
        live_rows.ALL_ROWS,
        live_rows.encode(3, 8),
        live_rows.encode(1, 5),  # 768 % 5 != 0 -> keeps all rows
        live_rows.NO_ROWS,
    ):
        live_cnt = live_rows.live_row_count(w_val, m)
        x_live_cg.copy_(x)
        if live_cnt < m:
            x_live_cg[live_cnt:].fill_(float("nan"))
        word.write(w_val)
        lr_graph.replay()
        torch.cuda.synchronize()
        ref_res, ref_li = mhc_post_collapse_norm(
            lr_cg_plane.finalize(), res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        assert torch.isfinite(cg_lr_res).all() and torch.isfinite(cg_mis_res).all()
        assert torch.equal(cg_lr_res, ref_res) and torch.equal(cg_lr_li, ref_li)
        assert torch.equal(cg_mis_res, ref_res) and torch.equal(cg_mis_li, ref_li)


@skip_pre_blackwell
def test_deepseek_v4_moe_deferred_fold_wiring() -> None:
    """``DeepseekV4MoE.forward(..., defer_moe_fold=True)`` produces ``MoeSharedAdd`` and BF16
    ``MoeCombinePlane`` (both separate and fused shared expert) and round-trips bit-identically
    through ``HCState`` and ``mHC.split_hc_lagged``."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4MoE
    from tensorrt_llm._torch.modules.mhc.hyper_connection import HCState
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeCombinePlane, MoeSharedAdd
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
    from tensorrt_llm._torch.moe import live_rows
    from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import MegaMoEUnreducedBF16
    from tensorrt_llm._torch.utils import EventType

    torch.manual_seed(11)
    m, hidden, topk, num_experts = 8, V41_REAL_HIDDEN_SIZE, 6, 128
    hc = _build_mhc(hidden)
    x_in, res, post, comb, pre, weight = _split_inputs(m)
    shared_out = torch.randn((m, hidden), dtype=torch.bfloat16, device="cuda")
    shared_out[m // 2 :].fill_(float("nan"))
    live_word = live_rows.LiveRowWord()
    live_word_t = live_word.tensor(res.device)
    live_word.write(live_rows.encode(1, 2))
    plane_bf16 = torch.randn((m, topk, hidden), dtype=torch.bfloat16, device="cuda")
    idx = torch.randint(0, num_experts, (m, topk), dtype=torch.int64, device="cuda")
    idx[0, -1] = -1
    scores = torch.rand((m, topk), dtype=torch.float32, device="cuda") + 0.1
    scores[0, -1] = float("nan")
    routed_ref = (
        MoeCombinePlane(
            shared=torch.zeros_like(shared_out),
            combine_plane=plane_bf16,
            topk_idx=idx,
            topk_score=scores,
            num_experts=num_experts,
            single_round=False,
        )
        .finalize()
        .contiguous()
    )

    class _FakeMegaBackend:
        def __init__(self, *, expose_plane: bool, fused_shared: bool) -> None:
            self.expose_plane = expose_plane
            self.fused_shared = fused_shared
            self.slot: list | None = None

        def supports_deferred_bf16_topk_reduce(self, num_tokens: int) -> bool:
            return self.expose_plane and num_tokens > 0

        @contextmanager
        def defer_bf16_topk_reduce(self):
            self.slot = [None]
            try:
                yield self.slot
            finally:
                self.slot = None

    def _make_stub_moe(
        *,
        expose_plane: bool,
        fused_shared: bool,
        aux_stream: torch.cuda.Stream | None = None,
    ) -> DeepseekV4MoE:
        moe = object.__new__(DeepseekV4MoE)
        torch.nn.Module.__init__(moe)
        backend = _FakeMegaBackend(expose_plane=expose_plane, fused_shared=fused_shared)
        moe.use_dp = True
        moe.mapping = SimpleNamespace(tp_size=1)
        moe.top_k = topk
        moe.aux_stream = aux_stream
        moe._post_routing_event = torch.cuda.Event()
        moe.event_dict = {
            EventType["Main"]: torch.cuda.Event(),
            EventType["MoeShared"]: torch.cuda.Event(),
        }
        moe.eager_overlap_min_tokens = None
        moe._per_layer_dynamic_eplb_enabled = False
        moe._full_tp_shared_piece = None
        moe.shared_output_scale = None
        moe.experts = SimpleNamespace(backend=backend, comm=None)
        shared_clean = torch.nan_to_num(shared_out, nan=0.0)
        moe.shared_experts = (
            None
            if fused_shared
            else (lambda x_arg: (x_arg * 0.25 + shared_clean).to(torch.bfloat16))
        )

        def _compute_routed(*_args, moe_hooks=None, **_kwargs):
            if moe_hooks is not None and moe_hooks.post_routing is not None:
                moe_hooks.post_routing()
            if backend.slot is not None:
                backend.slot[0] = MegaMoEUnreducedBF16(
                    combine_plane=plane_bf16,
                    topk_idx=idx,
                    num_experts=num_experts,
                    topk_score=scores,
                    shared_output=shared_out if fused_shared else None,
                    is_live=lambda: True,
                    shared_live_row_word=live_word_t if fused_shared else None,
                    shared_live_rows=m if fused_shared else None,
                )
                return torch.empty_like(shared_out)
            if fused_shared:
                return MoeCombinePlane(
                    shared=shared_out,
                    combine_plane=plane_bf16,
                    topk_idx=idx,
                    topk_score=scores,
                    num_experts=num_experts,
                    single_round=True,
                    shared_live_row_word=live_word_t,
                    shared_live_rows=m,
                ).finalize()
            return routed_ref

        moe.compute_routed_output = _compute_routed  # type: ignore[method-assign]
        return moe

    for expose_plane, fused_shared, expect_type in (
        (False, False, MoeSharedAdd),
        (True, False, MoeCombinePlane),
        (True, True, MoeCombinePlane),
    ):
        moe = _make_stub_moe(expose_plane=expose_plane, fused_shared=fused_shared)
        folded = moe.forward(x_in, defer_moe_fold=True)
        plain = moe.forward(x_in, defer_moe_fold=False)
        assert isinstance(folded, expect_type)
        assert isinstance(plain, torch.Tensor)
        # HCState.reduced_x_prev() must materialize folded wrappers identically for non-split users.
        state_mat = HCState.deferred(res, post, comb, folded, pre_mix=pre)
        assert torch.equal(state_mat.reduced_x_prev(), plain)
        # Split mHC boundary consumes the deferred wrapper directly and matches plain bit-for-bit.
        out_folded = hc.split_hc_lagged(folded, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
        out_plain = hc.split_hc_lagged(plain, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
        assert torch.equal(out_folded[0], out_plain[0])
        assert torch.equal(out_folded[4], out_plain[4])

    # Active aux_stream under with_multi_stream(True), both eager and inside CUDA graph capture,
    # covering the forked-stream separate-shared MoeSharedAdd and MoeCombinePlane paths.
    aux_stream = torch.cuda.Stream()
    warmup_stream = torch.cuda.Stream()
    for expose_plane, expect_type in ((False, MoeSharedAdd), (True, MoeCombinePlane)):
        moe_ms = _make_stub_moe(
            expose_plane=expose_plane, fused_shared=False, aux_stream=aux_stream
        )
        with with_multi_stream(True):
            folded_ms = moe_ms.forward(x_in, defer_moe_fold=True)
            plain_ms = moe_ms.forward(x_in, defer_moe_fold=False)
            assert isinstance(folded_ms, expect_type)
            assert isinstance(plain_ms, torch.Tensor)
            eager_f = hc.split_hc_lagged(folded_ms, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
            eager_p = hc.split_hc_lagged(plain_ms, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
            assert torch.equal(eager_f[0], eager_p[0]) and torch.equal(eager_f[4], eager_p[4])

            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                w_folded = moe_ms.forward(x_in, defer_moe_fold=True)
                hc.split_hc_lagged(w_folded, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
            torch.cuda.current_stream().wait_stream(warmup_stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cg_wrapped = moe_ms.forward(x_in, defer_moe_fold=True)
                cg_out = hc.split_hc_lagged(
                    cg_wrapped, res, post, comb, pre, weight, V41_RMS_NORM_EPS
                )
            cg_out[0].fill_(float("nan"))
            cg_out[4].fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(cg_out[0], eager_p[0]) and torch.equal(cg_out[4], eager_p[4])


@skip_pre_blackwell
def test_split_boundary_side_stream_in_cuda_graph() -> None:
    """Coefficients on a side stream, joined through the returned event, replay the eager split
    boundary under graph capture; they come from the BF16 residual like ``hc_coeffs`` and match
    ``pre_mapping_lagged`` bitwise on non-SM103 (or within FP32 summation tolerance on SM103's
    cluster coefficient kernel)."""
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    torch.manual_seed(2)
    hc = _build_mhc(V41_REAL_HIDDEN_SIZE)
    x, res, post, comb, pre, weight = _split_inputs(6)
    expected = hc.split_hc_lagged(x, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    for got, want, tol in zip(expected[1:4], hc.hc_coeffs(expected[0]), (1e-5, 1e-5, 1e-4)):
        torch.testing.assert_close(got, want, rtol=1e-3, atol=tol)
    # Non-SM103 uses the same pre_mapping_lagged path bitwise; SM103 uses 3xBF16 cluster MMA.
    full = hc.pre_mapping_lagged(expected[0], torch.ones_like(pre))
    if mhc_lowm._sm103_mhc_supported():
        for got, want in zip(expected[1:4], full[:3]):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    else:
        for got, want in zip(expected[1:4], full[:3]):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    side = torch.cuda.Stream()
    events = (torch.cuda.Event(), torch.cuda.Event())

    def run():
        out = hc.split_hc_lagged(
            x, res, post, comb, pre, weight, V41_RMS_NORM_EPS, coeff_stream=side, events=events
        )
        torch.cuda.current_stream().wait_event(out[-1])
        return out

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        run()
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(out[:5], expected[:5]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@skip_pre_blackwell
@pytest.mark.parametrize("m", [1, 24, 48, 96, 130, 200])
@torch.inference_mode()
def test_mhc_in_kernel_scale_padding_and_tma_pad_bitwise(
    monkeypatch: pytest.MonkeyPatch, m: int
) -> None:
    """In-kernel padding-row scale zeroing on the CuTe DSL path matches mxfp8_quantize bit for bit
    across all 128-row padded scale tiles (even from dirty allocator memory), keeps detached and
    derived-view scale aliases independent across subsequent calls, replays in CUDA graphs, and
    backs M=24/48 with SM103 TMA-aligned storage on both default and CuTe DSL paths."""
    from tensorrt_llm._torch.modules.mhc import mhc_lowm
    from tensorrt_llm._torch.modules.mxfp8_swapab import tma_padded_row_target
    from tensorrt_llm.math_utils import pad_up

    torch.manual_seed(m)
    x, res, post, comb, pre, weight = _split_inputs(m)
    args = (x, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    target = tma_padded_row_target(m)

    # Default dispatch path (uses SM103 C++ Cluster kernel for m <= 48 when built) still backs
    # M=24/48 with TMA-aligned storage and matches mxfp8_quantize on all live rows.
    _, def_li, (def_q, def_sf) = mhc_post_collapse_norm(*args, mxfp8=True)
    def_ref_q, def_ref_sf = torch.ops.trtllm.mxfp8_quantize(def_li, True)
    live_idx = _mxfp8_scale_index(m, V41_REAL_HIDDEN_SIZE)
    assert def_q.shape == (m, V41_REAL_HIDDEN_SIZE)
    assert def_q.untyped_storage().nbytes() >= target * V41_REAL_HIDDEN_SIZE
    assert torch.equal(def_q.view(torch.uint8), def_ref_q.view(torch.uint8).view(def_q.shape))
    assert torch.equal(def_sf[live_idx], def_ref_sf.view(torch.uint8).reshape(-1)[live_idx])

    # Exercise the CuTe DSL path across all sizes (including m <= 48 on SM103) to verify full
    # in-kernel zeroing of padding scale rows [m, pad_up(m, 128)).
    monkeypatch.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: False)
    _, ref_li = mhc_post_collapse_norm(*args)
    ref_q, ref_sf = torch.ops.trtllm.mxfp8_quantize(ref_li, True)
    ref_sf_flat = ref_sf.view(torch.uint8).reshape(-1)

    # Pre-dirty the CUDA allocator with 0xFF of the exact scale buffer size so any unwritten
    # padding scale byte in [m, pad_up(m, 128)) would surface as non-zero.
    nbytes = pad_up(m, 128) * V41_REAL_HIDDEN_SIZE // 32
    dirty = torch.full((nbytes,), 0xFF, dtype=torch.uint8, device=x.device)
    del dirty

    _, li0, (q0, sf0) = mhc_post_collapse_norm(*args, mxfp8=True)
    # Retain only detached and derived view/slice aliases and drop sf0; subsequent calls must
    # allocate independent storage and never overwrite retained views.
    sf0_alias = sf0.detach()
    sf0_view = sf0.view(torch.uint8)[:64]
    del sf0
    _, li1, (q1, sf1) = mhc_post_collapse_norm(*args, mxfp8=True)
    scaled_weight = (weight.float() * 256.0).to(torch.bfloat16)
    scaled_args = (x, res, post, comb, pre, scaled_weight, V41_RMS_NORM_EPS)
    _, scaled_ref_li = mhc_post_collapse_norm(*scaled_args)
    scaled_ref_q, scaled_ref_sf = torch.ops.trtllm.mxfp8_quantize(scaled_ref_li, True)
    _, li2, (q2, sf2) = mhc_post_collapse_norm(*scaled_args, mxfp8=True)

    # Bitwise match on ALL scale bytes including zeroed padding rows [m, pad_up(m, 128)).
    assert torch.equal(q0.view(torch.uint8), ref_q.view(torch.uint8).view(q0.shape))
    assert torch.equal(sf0_alias, ref_sf_flat)
    assert torch.equal(sf0_view, ref_sf_flat[:64])
    assert torch.equal(sf1, ref_sf_flat)
    assert torch.equal(q2.view(torch.uint8), scaled_ref_q.view(torch.uint8).view(q2.shape))
    assert torch.equal(sf2, scaled_ref_sf.view(torch.uint8).reshape(-1))
    assert torch.equal(li0, ref_li) and torch.equal(li1, ref_li) and torch.equal(li2, scaled_ref_li)

    # SM103 TMA row-alignment backing storage check.
    assert q0.shape == (m, V41_REAL_HIDDEN_SIZE)
    assert q0.untyped_storage().nbytes() >= target * V41_REAL_HIDDEN_SIZE

    # CUDA graph capture and replay preserve exact bitwise scale parity.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, _, (cap_q, cap_sf) = mhc_post_collapse_norm(*args, mxfp8=True)
    cap_sf.fill_(0xFF)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_q.view(torch.uint8), ref_q.view(torch.uint8).view(cap_q.shape))
    assert torch.equal(cap_sf, ref_sf_flat)


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize(
    "num_tokens,num_k_splits",
    # Hidden 5120's ladder picks at 48 and 256 tokens; both run the runtime-split big-fuse.
    [(48, 80), (256, 20)],
)
def test_fused_hc_lagged_half_mma_runtime_split_matches_eager(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int, num_k_splits: int
) -> None:
    """V4.1-Flash's lagged boundary on the half-MMA path at hidden 5120.

    Forces the tactic, so the lagged pre-mix variant of the runtime-split big-fuse runs. The
    split workspaces come back NaN-filled; the outputs must repeat bit for bit, match the same
    tactic with one split up to fp32 summation order, and match the eager composition.
    """
    if not _mhc_fused_hc_mma_available():
        pytest.skip("TF32 MMA fused_hc backend not available")
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    alloc_scratch = mhc_cuda._alloc_fused_hc_scratch

    def nan_filled_scratch(*args: object, **kwargs: object) -> tuple[torch.Tensor, ...]:
        y_acc, r_acc, done_counter = alloc_scratch(*args, **kwargs)
        return y_acc.fill_(float("nan")), r_acc.fill_(float("nan")), done_counter

    monkeypatch.setattr(mhc_cuda, "_alloc_fused_hc_scratch", nan_filled_scratch)
    hidden_size = V41_REAL_HIDDEN_SIZE
    module_prev = _build_mhc(hidden_size, seed=0)
    module = _build_mhc(hidden_size, seed=2)
    residual_prev = _residual(num_tokens, hidden_size, seed=1)
    x_prev = (_residual(num_tokens, hidden_size, seed=4)[:, 0, :]).contiguous()
    _, post_prev, comb_prev = module_prev.hc_coeffs(residual_prev)
    pre_ext = module_prev.hc_coeffs(_residual(num_tokens, hidden_size, seed=3))[0]
    torch.manual_seed(9)
    norm_w = (torch.rand(hidden_size, device="cuda") + 0.5).bfloat16()
    norm_eps = 1e-6

    residual_ref = module_prev.post_mapping(x_prev, residual_prev, post_prev, comb_prev)
    pre_ref, post_ref, comb_ref = module.hc_coeffs(residual_ref)
    li = mHC.collapse(residual_ref, pre_ext).float()
    li_ref = (
        li * torch.rsqrt(li.square().mean(-1, keepdim=True) + norm_eps) * norm_w.float()
    ).bfloat16()

    runner = mhc_cuda.MhcFusedHcRunner(
        n=V41_HC_MULT,
        hidden_size=hidden_size,
        rms_eps=module.norm_eps,
        hc_pre_eps=module.eps,
        hc_sinkhorn_eps=module.sinkhorn_eps,
        hc_post_mult_value=module.post_mult_value,
        sinkhorn_repeat=module.sinkhorn_iters,
    )
    inputs = [
        x_prev,
        residual_prev.contiguous(),
        post_prev.reshape(num_tokens, V41_HC_MULT).contiguous(),
        comb_prev.reshape(num_tokens, V41_HC_MULT, V41_HC_MULT).contiguous(),
        module.fn.contiguous(),
        module.scale,
        module.base,
    ]
    kwargs = {"pre_mix_ext": pre_ext, "norm_weight": norm_w, "norm_eps": norm_eps}

    def run(splits: int) -> tuple[torch.Tensor, ...]:
        tactic = ("fused_half_mma", 0, splits, 512, 1)
        return tuple(t.clone() for t in runner(inputs=inputs, tactic=tactic, **kwargs))

    outputs = run(num_k_splits)
    assert all(torch.isfinite(t.float()).all() for t in outputs), "non-finite output"
    assert all(torch.equal(a, b) for a, b in zip(outputs, run(num_k_splits))), "not reproducible"
    residual_cur, post_cur, comb_cur, layer_input, pre_cur = outputs
    one_split = run(1)
    torch.testing.assert_close(residual_cur, one_split[0], rtol=0, atol=0)
    for name, index in (("post_mix", 1), ("comb_mix", 2), ("pre_mix", 4)):
        torch.testing.assert_close(
            outputs[index], one_split[index], rtol=0, atol=1e-4, msg=f"{name} vs one split"
        )

    _assert_bf16_within_one_ulp(residual_cur, residual_ref.reshape_as(residual_cur), "residual_cur")
    torch.testing.assert_close(pre_cur.view_as(pre_ref), pre_ref, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(post_cur.view_as(post_ref), post_ref, rtol=1e-3, atol=3e-3)
    torch.testing.assert_close(comb_cur.view_as(comb_ref), comb_ref, rtol=1e-3, atol=5e-3)
    torch.testing.assert_close(layer_input.float(), li_ref.float(), rtol=2e-2, atol=2e-2)


@skip_pre_blackwell
@requires_cuda
def test_split_boundary_small_coefficients_exact() -> None:
    """At 17-64 rows the one-launch coefficients match a float64 evaluation as the FMA GEMM + bigfuse
    path does, and replay from a CUDA graph with the coefficients on a side stream bit for bit."""
    rows = 48
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=3, single_pass=True)
    if not module._small_coefficients_ready(rows):
        pytest.skip("the one-launch coefficient kernel needs SM100/SM103")
    torch.manual_seed(rows)
    x, res, post, comb, pre, weight = _split_inputs(rows)
    expected = module.split_hc_lagged(x, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    flat = expected[0].reshape(rows, -1).double()
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.norm_eps)
    reference = module.split_sinkhorn(flat @ module.fn.double().t() * rstd)
    fma = module.pre_mapping_lagged(expected[0], torch.ones_like(pre))[:3]
    for got, old, want in zip(expected[1:4], fma, reference):
        want = want.reshape(got.shape)
        torch.testing.assert_close(got.double(), want, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(old.double().reshape(got.shape), want, rtol=1e-6, atol=1e-7)

    side = torch.cuda.Stream()
    events = (torch.cuda.Event(), torch.cuda.Event())

    def run():
        out = module.split_hc_lagged(
            x, res, post, comb, pre, weight, V41_RMS_NORM_EPS, coeff_stream=side, events=events
        )
        torch.cuda.current_stream().wait_event(out[5])
        return out

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        run()
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(out[:5], expected[:5]):
        assert torch.equal(got, want)


@skip_pre_blackwell
@requires_cuda
@with_multi_stream(True)
def test_split_boundary_replicated_coefficients_one_launch() -> None:
    """Check mixer precision and coefficient reuse across a captured split boundary."""
    import tensorrt_llm._torch.modules.mhc.mhc_cuda as mhc_cuda
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import _sm103_mhc_supported

    rows = 6
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=5)
    module.replicated = True
    major, minor = torch.cuda.get_device_capability()
    sm = major * 10 + minor
    if sm not in (100, 103, 107):
        pytest.skip("FMA coefficients require SM100, SM103 or SM107")
    # SM103 and SM107 multiply the stored FP32 mixer; SM100 a TF32 copy, as DeepGEMM rounds it.
    use_fp32 = sm in (103, 107)
    if not use_fp32 and mhc_cuda._get_dg_fn() is None:
        pytest.skip("DeepGEMM is needed for the TF32 reference")

    def fp64_reference(residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = residual.flatten(1).double()
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.norm_eps)
        return module.split_sinkhorn(flat @ module.fn.double().t() * rstd)

    torch.manual_seed(rows)
    x, res, post, comb, pre, weight = _split_inputs(rows)
    if _sm103_mhc_supported():
        from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma

        # A fresh boundary must use the cluster kernel even if another module compiled FMA.
        cold_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold_graph):
            cold = module.lagged_coefficients(res)
        cold_graph.replay()
        assert module._fma_weight is None
        with with_multi_stream(False):
            eager = module.lagged_coefficients(res)
        assert module._fma_weight is None
        cluster = module._run_sm103_coefficients(res, False)
        for got, inline, want, ref in zip(cold, eager, cluster, fp64_reference(res), strict=True):
            assert torch.equal(got, want)
            assert torch.equal(inline, want)
            torch.testing.assert_close(got.double(), ref.reshape_as(got), rtol=1e-5, atol=1e-6)

        # A failed counter allocation must leave the next warm-up free to retry.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fma, "fma_counter", Mock(side_effect=torch.OutOfMemoryError))
            with pytest.raises(torch.OutOfMemoryError):
                module.lagged_coefficients(res)
        assert module._fma_weight is None

    expected = module.split_hc_lagged(x, res, post, comb, pre, weight, V41_RMS_NORM_EPS)
    residual = expected[0]
    assert module._fma_weight is not None
    if use_fp32:
        assert module._fma_weight.data_ptr() == module.fn.data_ptr()
        old_pre, old_post, old_comb = fp64_reference(residual)
    else:
        assert module._fma_weight.data_ptr() != module.fn.data_ptr()
        runner = mhc_cuda._get_pre_mapping_runner(
            module.mult,
            module.hidden_size,
            module.norm_eps,
            module.eps,
            module.sinkhorn_eps,
            module.post_mult_value,
            module.sinkhorn_iters,
        )
        old_post, old_comb, _, old_pre = runner.forward(
            [residual.reshape(rows, -1), module.fn, residual, module.scale, module.base],
            tactic=("dg_splitk", 0, 0, 128),
            pre_mix_ext=torch.ones(rows, module.mult, device="cuda"),
            bigfuse_residual=torch.zeros(rows, module.mult, 8, dtype=torch.bfloat16, device="cuda"),
        )
    for got, old in zip(expected[1:4], (old_pre, old_post, old_comb)):
        if use_fp32:
            torch.testing.assert_close(got.double(), old.reshape_as(got), rtol=1e-5, atol=1e-6)
        else:
            torch.testing.assert_close(got, old.reshape_as(got), rtol=1e-4, atol=1e-5)

    x_next = torch.randn_like(x)
    expected_next = module.split_hc_lagged(
        x_next, residual, expected[2], expected[3], expected[1], weight, V41_RMS_NORM_EPS
    )
    side = torch.cuda.Stream()
    events = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(2)]

    def run():
        out = module.split_hc_lagged(
            x,
            res,
            post,
            comb,
            pre,
            weight,
            V41_RMS_NORM_EPS,
            coeff_stream=side,
            events=events[0],
            coefficients_release_after_wait=True,
        )
        torch.cuda.current_stream().wait_event(out[5])
        nxt = module.split_hc_lagged(
            x_next,
            out[0],
            out[2],
            out[3],
            out[1],
            weight,
            V41_RMS_NORM_EPS,
            coeff_stream=side,
            events=events[1],
        )
        torch.cuda.current_stream().wait_event(nxt[5])
        return out[:5] + nxt[:5]

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        run()
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    # The next boundary reads the residual before its wait and the coefficients after it: a launch
    # or a wait that did not cover their writes would read these NaNs.
    for t in out[:4]:
        t.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(out, expected[:5] + expected_next[:5]):
        assert torch.equal(got, want)

    if use_fp32:
        # A replacement must refresh the weight storage held by the captured mixer.
        captured_weight = module._fma_weight
        assert captured_weight is not None
        with torch.no_grad():
            module.fn = torch.nn.Parameter(-0.5 * module.fn, requires_grad=module.fn.requires_grad)
            module.cache_derived_state()
        assert module._fma_weight is captured_weight
        graph.replay()
        torch.cuda.synchronize()
        refreshed = fp64_reference(out[0])
        assert not torch.equal(out[1], expected[1])
        for got, want in zip(out[1:4], refreshed):
            torch.testing.assert_close(got.double(), want.reshape_as(got), rtol=1e-5, atol=1e-6)


@skip_pre_blackwell
@requires_cuda
# 768 / 960: the vector-width cases; 204 / 255 / 765 / 1020: DEP16 decode rows of the draft and the
# target at 51 and 255 requests per rank (four- and three-token drafts), the attention-DP split on SM107.
@pytest.mark.parametrize("num_tokens", [204, 255, 765, 768, 960, 1020])
def test_split_boundary_above_low_m_matches_fused(num_tokens: int, monkeypatch) -> None:
    """Above 64 rows the split boundary's coefficient half is one CuTe DSL launch with the stream
    boundary's coefficients, up to the FP32 summation order on tcgen05 (from 512 rows on
    SM100/SM103; on SM103 also up to the TF32 rounding the stream kernel applies to the mixer);
    the whole split boundary matches the fused one (residual bit-exact, layer_input within one BF16
    ulp, its MXFP8 copy the native quantizer's), and its collapse-only form matches the stream
    boundary.

    Check the vector width at 768 and 960 rows. At 768 rows, replicated and folded inputs
    must match the default four-vector result bit for bit.
    """
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    if num_tokens == 768 and not (mhc_lowm._sm103_mhc_supported() and mhc_lowm._sm_count() == 152):
        pytest.skip("the two-vector case requires SM103 mHC support and 152 SMs")

    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    kernel = hyper_connection._boundary_kernel(torch.device("cuda"), V41_REAL_HIDDEN_SIZE)
    if not module.coefficient_kernel_ready(num_tokens):
        pytest.skip("the CuTe DSL mHC kernels need SM100/SM103")
    residual_prev = _residual(num_tokens, V41_REAL_HIDDEN_SIZE, seed=1)
    x_prev = _residual(num_tokens, V41_REAL_HIDDEN_SIZE, seed=4)[:, 0, :].contiguous()
    pre_prev, post_prev, comb_prev = module.hc_coeffs(residual_prev)
    torch.manual_seed(9)
    norm_w = (torch.rand(V41_REAL_HIDDEN_SIZE, device="cuda") + 0.5).bfloat16()
    args = (x_prev, residual_prev, post_prev, comb_prev, pre_prev, norm_w, 1e-6)

    fused = module.fused_hc_lagged(*args)
    with monkeypatch.context() as mp:
        compile_norm = Mock(wraps=mhc_lowm._compiled_post_collapse_norm)
        mp.setattr(mhc_lowm, "_compiled_post_collapse_norm", compile_norm)
        split = module.split_hc_lagged(*args, mxfp8=True, allow_rms_reorder=True)
        if num_tokens in (768, 960):
            assert compile_norm.call_args.kwargs["vectors"] == (2 if num_tokens == 768 else 4)
            mp.setattr(module, "replicated", True)
            replica = module.split_hc_lagged(*args, mxfp8=True, allow_rms_reorder=True)
            assert compile_norm.call_args.kwargs["vectors"] == 4
            assert torch.equal(split[0], replica[0])
            _assert_bf16_within_one_ulp(split[4], replica[4], "replicated layer_input")
        if num_tokens == 768:
            mp.setattr(module, "replicated", False)
            add = mhc_lowm.MoeSharedAdd(x_prev, torch.zeros_like(x_prev))
            folded = module.split_hc_lagged(add, *args[1:], mxfp8=True, allow_rms_reorder=True)
            assert compile_norm.call_args.kwargs["vectors"] == 4
            plain = module.split_hc_lagged(add.finalize(), *args[1:], mxfp8=True)
            for result in (folded, replica):
                for lhs, rhs in zip(
                    (result[0], result[4], *result[6]), (plain[0], plain[4], *plain[6])
                ):
                    assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))
    # Reading the residual after the dependency wait (an FFN entry behind mega_mhc) changes no bit.
    late = module.split_hc_lagged(
        *args, mxfp8=True, residual_after_wait=True, allow_rms_reorder=True
    )
    for got, want in zip(late[:5], split[:5]):
        assert torch.equal(got, want)
    assert torch.equal(split[0], fused[0])
    _assert_bf16_within_one_ulp(split[4], fused[4], "layer_input")
    values, scales = split[6]
    ref_values, ref_scales = torch.ops.trtllm.mxfp8_quantize(split[4], True)
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    index = _mxfp8_scale_index(num_tokens, V41_REAL_HIDDEN_SIZE)
    assert torch.equal(scales.view(-1)[index], ref_scales.view(-1)[index])
    # The fused boundary of up to one wave reduces the mixes in another order.
    for got, want in zip(split[1:4], fused[1:4]):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    # The collapse-only stream boundary (MhcStreamKernel + MhcFinalizeKernel) of the new residual.
    monkeypatch.setattr(kernel, "MAX_TOKENS", 0)
    stream = kernel.mhc_boundary(
        None,
        split[0],
        None,
        None,
        pre_prev.view(num_tokens, -1),
        module._boundary_weight,
        module.scale,
        module.base,
        norm_w,
        module.norm_eps,
        module.eps,
        module.sinkhorn_eps,
        module.post_mult_value,
        1e-6,
        module.sinkhorn_iters,
    )
    exact = module.tc_rows(num_tokens) and module._tc_weight.shape[0] == tc.N_EXACT
    tolerance = dict(rtol=1e-4, atol=1e-5) if exact else dict(rtol=1e-5, atol=1e-6)
    for got, want in zip(split[1:4], stream[1:4]):
        torch.testing.assert_close(got.reshape(want.shape), want, **tolerance)
    # The collapse-only split boundary (an entry whose residual is resolved) of the same residual.
    entry = module.split_hc_lagged(None, split[0], None, None, pre_prev, norm_w, 1e-6, mxfp8=True)
    _assert_bf16_within_one_ulp(entry[4], stream[4].view_as(entry[4]), "collapse-only layer_input")
    values, scales = entry[6]
    ref_values, ref_scales = torch.ops.trtllm.mxfp8_quantize(entry[4], True)
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scales.view(-1)[index], ref_scales.view(-1)[index])
    for got, want in zip(entry[1:4], split[1:4]):
        assert torch.equal(got, want)


@skip_pre_blackwell
@requires_cuda
@pytest.mark.parametrize("num_tokens", [255, 1020])
def test_split_boundary_above_low_m_cuda_graph(num_tokens: int) -> None:
    """Above 64 rows the split boundary with its coefficients on a side stream replays the eager
    split boundary bit for bit under graph capture."""
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=2, single_pass=True)
    if not module.coefficient_kernel_ready(num_tokens):
        pytest.skip("the CuTe DSL mHC coefficient kernel needs SM100/SM103/SM107")
    torch.manual_seed(5)
    x, res, post, comb, pre, weight = _split_inputs(num_tokens)
    side = torch.cuda.Stream()
    events = (torch.cuda.Event(), torch.cuda.Event())

    def run():
        out = module.split_hc_lagged(
            x, res, post, comb, pre, weight, V41_RMS_NORM_EPS, coeff_stream=side, events=events
        )
        torch.cuda.current_stream().wait_event(out[-1])
        return out

    expected = [t.clone() for t in run()[:5]]
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        run()
    torch.cuda.current_stream().wait_stream(capture_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(out[:5], expected):
        assert torch.equal(got, want)


@skip_pre_blackwell
@requires_cuda
# 6: a decode step's rows; 204 / 765 / 1020: DEP16 draft and target rows at 51 and 255 requests per rank
@pytest.mark.parametrize("num_tokens", [6, 204, 765, 1020])
def test_post_update_folds_shared_add_bitwise(num_tokens: int) -> None:
    """The CuTe post update gives the C++ post mapping's bits, and with a `MoeSharedAdd` its fold gives those of
    `torch.add(shared, routed)` followed by the post mapping, eager and in a CUDA graph."""
    from tensorrt_llm._torch.modules.mhc.mhc_cuda import mhc_post_mapping_cuda
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeSharedAdd, mhc_post_update

    torch.manual_seed(13)
    hidden, mult = V41_REAL_HIDDEN_SIZE, V41_HC_MULT
    _, res, post, comb, _, _ = _split_inputs(num_tokens)
    shared = torch.randn(num_tokens, hidden, device="cuda").to(torch.bfloat16)
    routed = torch.randn(num_tokens, hidden, device="cuda").to(torch.bfloat16)
    routed[:, :8] = -0.0  # signed zeros: torch.add keeps -0 + -0 = -0
    shared[:, :8] = -0.0
    want = mhc_post_mapping_cuda(res, shared + routed, post, comb, mult)
    assert torch.equal(mhc_post_update(shared + routed, res, post, comb), want.view(res.shape))
    got = mhc_post_update(MoeSharedAdd(shared=shared, routed=routed), res, post, comb)
    assert torch.equal(got, want.view(res.shape))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mhc_post_update(MoeSharedAdd(shared=shared, routed=routed), res, post, comb)
    routed.copy_(torch.randn_like(routed))
    graph.replay()
    torch.cuda.synchronize()
    want = mhc_post_mapping_cuda(res, shared + routed, post, comb, mult)
    assert torch.equal(out, want.view(res.shape))


@skip_pre_blackwell
@requires_cuda
def test_mixer_projection_kernel_matches_torch_fallback():
    """FMA kernel vs torch fallback, compared at tensor scale (mixed-sign dot products)."""
    module = _build_mhc()
    x = _residual(96)

    kernel = module.mixer_projection(x)

    flat = x.flatten(-2, -1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.norm_eps)
    fallback = torch.nn.functional.linear(flat, module.fn.float()) * rsqrt

    scale = fallback.abs().max()
    rel = (kernel - fallback).abs().max() / scale
    assert rel < 1e-3, f"FMA kernel and torch fallback diverge by {rel:.3e} of tensor scale"


def _block(module_attn: mHC, module_ffn: mHC, x, pre_mix, sublayer, *, lagged: bool):
    """Two-sublayer block, in both wirings, with everything else held identical."""
    residual = x
    attn_pre, attn_post, attn_comb = module_attn.hc_coeffs(x)
    x = mHC.collapse(x, pre_mix if lagged else attn_pre)
    x = sublayer(x, "attn")
    x = module_attn.post_mapping(x, residual, attn_post, attn_comb)

    residual = x
    ffn_pre, ffn_post, ffn_comb = module_ffn.hc_coeffs(x)
    x = mHC.collapse(x, attn_pre if lagged else ffn_pre)
    x = sublayer(x, "ffn")
    x = module_ffn.post_mapping(x, residual, ffn_post, ffn_comb)
    return x, ffn_pre


@skip_pre_blackwell
@requires_cuda
def test_lag_changes_the_block_output():
    """Lagged and unlagged block wiring must give different outputs."""
    module_attn = _build_mhc(seed=0)
    module_ffn = _build_mhc(seed=2)
    x = _residual(32)
    pre_mix = module_ffn.hc_coeffs(_residual(32, seed=3))[0]

    torch.manual_seed(7)
    weights = {
        k: (
            torch.randn(V41_HIDDEN_SIZE, V41_HIDDEN_SIZE, device="cuda") / V41_HIDDEN_SIZE**0.5
        ).bfloat16()
        for k in ("attn", "ffn")
    }

    def sublayer(h, kind):
        return torch.nn.functional.silu(h.float()).bfloat16() @ weights[kind]

    lagged, _ = _block(module_attn, module_ffn, x, pre_mix, sublayer, lagged=True)
    unlagged, _ = _block(module_attn, module_ffn, x, pre_mix, sublayer, lagged=False)

    rel = (lagged.float() - unlagged.float()).abs().max() / unlagged.float().abs().max()
    assert rel > 1e-2, f"lagged and unlagged wiring agree to {rel:.3e} — gate is blind"


# ---------------------------------------------------------------------------
# SM103 256-bit / Hardware-Cluster mHC, Norm, Quant & TopkReduce regressions
# ---------------------------------------------------------------------------


def _require_sm103_mhc() -> None:
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import _sm103_mhc_supported

    if not _sm103_mhc_supported():
        pytest.skip("SM103 mHC/Norm fused kernels require an SM103 GPU and sm_103a build")


def _call_pcn_sm103(
    x: torch.Tensor,
    res_flat: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    *,
    fold_rows_addr: int = 0,
    fold_scores_addr: int = 0,
    fold_idx_addr: int = 0,
    plane_row_bytes: int = 0,
    plane_k_bytes: int = 0,
    idx_row_elems: int = 0,
    norm_eps: float = V41_RMS_NORM_EPS,
    fold_mode: int = 0,
    fold_topk: int = 0,
    fold_num_experts: int = 0,
    post_update: bool = True,
    fold_has_scores: bool = False,
    fold_idx_i32: bool = True,
    quant_mode: int = 0,
    res_after_wait: bool = False,
    cluster_size: int = 0,
    use_pdl: bool = False,
) -> None:
    torch.ops.trtllm.mhc_post_collapse_norm_sm103(
        x,
        res_flat,
        post,
        comb,
        pre,
        weight,
        res_out,
        out,
        0,
        0,
        0,
        0,
        fold_rows_addr,
        fold_scores_addr,
        fold_idx_addr,
        plane_row_bytes,
        plane_k_bytes,
        idx_row_elems,
        0,
        0,
        0,
        0,
        norm_eps,
        fold_mode,
        fold_topk,
        fold_num_experts,
        post_update,
        fold_has_scores,
        fold_idx_i32,
        quant_mode,
        res_after_wait,
        cluster_size,
        use_pdl,
    )


@pytest.mark.cpu_only
def test_sm103_fail_closed_on_non_sm103(monkeypatch: pytest.MonkeyPatch):
    """Non-SM103 devices fail closed and never dispatch into SM103-only kernels."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection as csa2_proj
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import sm103_support
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (10, 0))
    mhc_lowm._sm103_mhc_supported.cache_clear()
    monkeypatch.setattr(sm103_support, "_SM103_DEVICE_CACHE", {})
    try:
        assert not mhc_lowm._sm103_mhc_supported()
        assert not csa2_proj._sm103_norm_quant_supported(torch.device("cuda:0"))
    finally:
        mhc_lowm._sm103_mhc_supported.cache_clear()


@requires_cuda
def test_sm103_mhc_coef_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both grids and changed-input graph replay must preserve every FP32 coefficient."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("tcgen05 mHC V2 targets SM103")
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc_v2 as v2

    # Nine tiles need 36 work items, so only the smaller grid loops. The last warp is partial.
    m = 1025
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, single_pass=True)
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    assert not module._use_tc_v2(511) and module._use_tc_v2(512)
    assert module._use_tc_v2(2048) and not module._use_tc_v2(2049)
    with monkeypatch.context() as guard:
        guard.setenv("FORCE_DETERMINISTIC", "1")
        assert not module._use_tc_v2(m)
    with monkeypatch.context() as guard:
        guard.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 0))
        assert not module._use_tc_v2(m)
    with autotune(), monkeypatch.context() as guard:
        module.tune_split_coefficients(1024)
        guard.setattr(module, "replicated", True)
        assert not module._use_tc_v2(m)
        module.tune_split_coefficients(2048)
        assert not tuner.profiling_cache.get_specific_custom_op(v2._OP)
    assert module.coefficient_kernel_ready(m)
    assert module._tc_weight is not None and module._tc_counters is not None
    residual = _residual(m, V41_REAL_HIDDEN_SIZE)
    args = (
        residual,
        module._tc_weight,
        module.scale,
        module.base,
        module.norm_eps,
        module.eps,
        module.sinkhorn_eps,
        module.post_mult_value,
        module.sinkhorn_iters,
        module._tc_counters,
    )
    expected = tc.mhc_coefficients_tc(*args)
    for got, want in zip(expected, _tc_reference_coefficients(module, residual), strict=True):
        torch.testing.assert_close(got.double(), want.view_as(got), rtol=1e-5, atol=1e-6)
    for cap, deferred in ((32, False), (64, False), (64, True)):
        actual = v2.mhc_coefficients_tc_v2(*args, max_ctas=cap, deferred_sinkhorn=deferred)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    # A partial cache can hit the first bucket while a later bucket still needs profiling.
    cache = tuner.profiling_cache
    with with_multi_stream(False), autotune():
        module.tune_split_coefficients(2048)
        entries = cache.get_specific_custom_op(v2._OP)
        keys = {key[3][0][0]: key for key in entries}
        assert set(keys) == {1152, 1536, 2048}
        cache.drop_entry(keys[1536])
        module.tune_split_coefficients(2048)
        assert keys[1536] in cache.get_specific_custom_op(v2._OP)

    # Force a non-default hit. Equal outputs alone cannot distinguish a cache miss.
    key = keys[1152]
    cache[key] = (0, 32, entries[key][2])
    launch = tc.mhc_coefficients_tc
    recorded = Mock(wraps=launch)
    monkeypatch.setattr(tc, "mhc_coefficients_tc", recorded)
    graph = torch.cuda.CUDAGraph()
    with with_multi_stream(True):
        module.lagged_coefficients(residual)
        with torch.cuda.graph(graph):
            # Hide readiness entries locally so prior JIT cache hits cannot mask a cold capture.
            with monkeypatch.context() as cold:
                cold.setattr(tc, "_COMPILED", set())
                assert not module.coefficient_kernel_ready(m)
                with pytest.raises(RuntimeError, match="Warm up mHC coefficients"):
                    v2.mhc_coefficients_tc_v2(*args)
            with monkeypatch.context() as partial:
                partial.setattr(v2.mhc_boundary, "_COMPILED", set())
                assert module.coefficient_kernel_ready(m)
                with pytest.raises(RuntimeError, match="Warm up mHC coefficients"):
                    v2.mhc_coefficients_tc_v2(*args, deferred_sinkhorn=True)
            deferred_outputs = v2.mhc_coefficients_tc_v2(*args, deferred_sinkhorn=True)
            outputs = module.lagged_coefficients(residual, release_after_wait=True)
    assert [call.kwargs["max_ctas"] for call in recorded.call_args_list] == [32, 64, 32]
    for _ in range(2):
        residual.normal_()
        graph.replay()
        for got, deferred_got, want in zip(outputs, deferred_outputs, launch(*args)):
            assert torch.equal(got.view_as(want), want)
            assert torch.equal(deferred_got, want)
        assert not module._tc_counters.any()


@requires_cuda
@pytest.mark.parametrize("num_tokens", [6, 12, 24, 48, 96, 128])
def test_sm103_mhc_coef_exact_and_cuda_graph(num_tokens: int):
    """SM103 cluster mHC coefficient kernel matches FP64 reference, stays ready in CG & replays."""
    _require_sm103_mhc()
    module = _build_mhc(V41_REAL_HIDDEN_SIZE, seed=11)
    residual = _residual(num_tokens, V41_REAL_HIDDEN_SIZE, seed=17)

    pre, post, comb = module.lagged_coefficients(residual)
    flat = residual.reshape(num_tokens, -1).double()
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.norm_eps)
    ref_pre, ref_post, ref_comb = module.split_sinkhorn(flat @ module.fn.double().t() * rstd)
    for got, want in zip((pre, post, comb), (ref_pre, ref_post, ref_comb)):
        want = want.reshape(got.shape)
        torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)
        cos = F.cosine_similarity(got.float().reshape(1, -1), want.float().reshape(1, -1)).item()
        assert cos >= 0.999999

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # 65-128-row decode graphs must keep coefficient_kernel_ready(M)=True without CuTe JIT.
        assert module.coefficient_kernel_ready(num_tokens)
        cg_out = module.lagged_coefficients(residual)
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(cg_out, (pre, post, comb)):
        assert torch.equal(got, want)

    # Chained PDL: release_after_wait=True followed immediately by cluster PostCollapseNorm
    # must read the newly written coefficients (not stale values) after its PDL wait.
    if num_tokens <= 48:
        x_p, res_p, _, _, _, norm_w = _split_inputs(num_tokens)
        ref_res, ref_li = mhc_post_collapse_norm(
            x_p, res_p, post, comb, pre, norm_w, V41_RMS_NORM_EPS
        )
        chain_graph = torch.cuda.CUDAGraph()
        static_res = residual.clone()
        with torch.cuda.graph(chain_graph):
            c_pre, c_post, c_comb = module.lagged_coefficients(static_res, release_after_wait=True)
            c_res, c_li = mhc_post_collapse_norm(
                x_p, res_p, c_post, c_comb, c_pre, norm_w, V41_RMS_NORM_EPS
            )
        chain_graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(c_res, ref_res)
        assert torch.equal(c_li, ref_li)


@requires_cuda
def test_sm103_mhc_tf32_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay a split boundary with new inputs and check both coefficient release points."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_coefficients import (
        hc_coefficients_fma,
        hc_fma_state,
    )

    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("The six-row TF32 kernel requires an SM103 GPU")
    hidden = V41_REAL_HIDDEN_SIZE
    rows = 6
    module = _build_mhc(hidden, seed=11)
    x, residual, post, comb, pre, norm = _split_inputs(rows)
    compile_kernel = Mock(wraps=fma._compile)
    monkeypatch.setattr(fma, "_compile", compile_kernel)
    weight, counter = hc_fma_state(module.fn, hidden, module.sinkhorn_iters)

    device = residual.get_device()
    compile_kernel.assert_any_call(rows, hidden, module.sinkhorn_iters, device, True)

    # The default launcher must retain low FP32 bits even at the MMA shape.
    assert not torch.equal(module.fn, weight)
    raw = fma.mhc_coefficients_fma(
        residual.flatten(1),
        module.fn,
        module.scale,
        module.base,
        module.norm_eps,
        module.eps,
        module.eps,
        module.post_mult_value,
        module.sinkhorn_iters,
        counter,
    )
    compile_kernel.assert_called_with(rows, hidden, module.sinkhorn_iters, device, False)
    flat = residual.flatten(1).double()
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.norm_eps)
    reference = module.split_sinkhorn(flat @ module.fn.double().t() * rstd)
    for got, want in zip(raw, reference, strict=True):
        torch.testing.assert_close(got.double(), want.reshape_as(got), rtol=1e-5, atol=1e-6)

    def v2(res: torch.Tensor, release: bool) -> tuple[torch.Tensor, ...]:
        out = hc_coefficients_fma(
            res,
            weight,
            counter,
            module.scale,
            module.base,
            module.mult,
            module.sinkhorn_iters,
            module.norm_eps,
            module.eps,
            module.post_mult_value,
            release_after_wait=release,
        )

        compile_kernel.assert_called_with(rows, hidden, module.sinkhorn_iters, device, True)
        return out

    def produce() -> torch.Tensor:
        return mhc_post_collapse_norm(x, residual, post, comb, pre, norm, module.norm_eps)[0]

    def consume(res: torch.Tensor, coeffs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        gates, update, matrix = coeffs
        return mhc_post_collapse_norm(x, res, update, matrix, gates, norm, module.norm_eps)

    # Warm up the boundary kernels before capture.
    current = produce()
    consume(current, v2(current, False))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        current = produce()
        attn = v2(current, True)
        boundary = consume(current, attn)
        ffn = v2(current, False)

    for seed in (19, 23):
        residual.copy_(_residual(rows, hidden, seed=seed))
        graph.replay()
        assert counter.item() == 0
        eager = produce()
        baseline = fma.mhc_coefficients_fma(
            eager.flatten(1),
            weight,
            module.scale,
            module.base,
            module.norm_eps,
            module.eps,
            module.eps,
            module.post_mult_value,
            module.sinkhorn_iters,
            counter,
        )
        for got, other, want in zip(ffn, attn, baseline, strict=True):
            torch.testing.assert_close(got, want.view_as(got), rtol=5e-5, atol=1e-6)
            assert torch.equal(got, other)
        for got, want in zip(boundary, consume(eager, ffn), strict=True):
            assert torch.equal(got, want)


@requires_cuda
@pytest.mark.parametrize("num_tokens", [1, 6, 24, 48])
@pytest.mark.parametrize("fold_kind", ["plain", "shared_add", "bf16"])
def test_sm103_post_collapse_norm_cluster_and_postmoe_fold(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int, fold_kind: str
):
    """SM103 C=5/3/2 cluster PostCollapseNorm matches CuTe bit-for-bit and folds lossless BF16 MoE."""
    _require_sm103_mhc()
    from tensorrt_llm._torch.modules.mhc import mhc_lowm
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeCombinePlane, MoeSharedAdd

    torch.manual_seed(23 + num_tokens)
    hidden = V41_REAL_HIDDEN_SIZE
    x, res, post, comb, pre, weight = _split_inputs(num_tokens)

    if fold_kind == "plain":
        x_in = x
        x_ref = x
    elif fold_kind == "shared_add":
        # Non-contiguous strided routed tensor exercises contiguous keep-alive lifetime.
        routed_wide = torch.randn(num_tokens, hidden * 2, device="cuda", dtype=torch.bfloat16)
        routed = routed_wide[:, ::2]
        assert not routed.is_contiguous()
        x_in = MoeSharedAdd(shared=x, routed=routed)
        x_ref = x_in.finalize()
    else:
        plane = torch.randn(num_tokens, 6, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
        idx = torch.randint(0, 384, (num_tokens, 6), device="cuda", dtype=torch.int32)
        idx[:, -1] = -1
        scores = (torch.rand(num_tokens, 6, device="cuda", dtype=torch.float32) + 0.1).contiguous()
        scores[:, -1] = float("nan")
        x_in = MoeCombinePlane(
            shared=x,
            combine_plane=plane,
            topk_idx=idx,
            num_experts=384,
            topk_score=scores,
            single_round=True,
        )
        x_ref = x_in.finalize()

    sq_sm103 = torch.empty((num_tokens,), device="cuda", dtype=torch.float32)
    sq_cute = torch.empty((num_tokens,), device="cuda", dtype=torch.float32)
    with monkeypatch.context() as mp:
        mp.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: False)
        ref_res, ref_li, (ref_q, ref_sf) = mhc_post_collapse_norm(
            x_ref, res, post, comb, pre, weight, V41_RMS_NORM_EPS, mxfp8=True, out_sq_buf=sq_cute
        )
    out_res, out_li, (out_q, out_sf) = mhc_post_collapse_norm(
        x_in, res, post, comb, pre, weight, V41_RMS_NORM_EPS, mxfp8=True, out_sq_buf=sq_sm103
    )
    # Plain (C=5/C=3), shared_add, and weighted bf16 fold all match CuTe bit-for-bit (rtol=0, atol=0).
    assert torch.equal(out_res, ref_res)
    assert torch.equal(out_li, ref_li)
    torch.testing.assert_close(sq_sm103, sq_cute, rtol=1e-5, atol=1e-4)
    q_ref_exact, sf_ref_exact = torch.ops.trtllm.mxfp8_quantize(out_li, True)
    assert torch.equal(out_q.view(torch.uint8), q_ref_exact.view(torch.uint8))
    index = _mxfp8_scale_index(num_tokens, hidden)
    assert torch.equal(out_sf[index], sf_ref_exact.view(torch.uint8).reshape(-1)[index])

    # Unindexed deferred plane (num_experts=0) sums all slots cleanly without null deref.
    if isinstance(x_in, MoeCombinePlane) and num_tokens == 24:
        valid_scores = (
            torch.rand(num_tokens, 6, device="cuda", dtype=torch.float32) + 0.1
        ).contiguous()
        unindexed = MoeCombinePlane(
            shared=x,
            combine_plane=x_in.combine_plane,
            topk_idx=None,
            num_experts=0,
            topk_score=valid_scores,
            single_round=x_in.single_round,
        )
        u_ref_res, u_ref_li = mhc_post_collapse_norm(
            unindexed.finalize(), res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        u_out_res, u_out_li = mhc_post_collapse_norm(
            unindexed, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        assert torch.equal(u_out_res, u_ref_res)
        assert torch.equal(u_out_li, u_ref_li)

        # shared_live_row_word must bypass SM103 cluster fold and preserve exact live-row masking.
        live_word = torch.tensor([(4 << 16) | 2], device="cuda", dtype=torch.int32)
        lr_plane = MoeCombinePlane(
            shared=x,
            combine_plane=x_in.combine_plane,
            topk_idx=x_in.topk_idx,
            num_experts=384,
            topk_score=x_in.topk_score,
            single_round=False,
            shared_live_row_word=live_word,
            shared_live_rows=num_tokens,
        )
        lr_ref_res, lr_ref_li = mhc_post_collapse_norm(
            lr_plane.finalize(), res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        lr_out_res, lr_out_li = mhc_post_collapse_norm(
            lr_plane, res, post, comb, pre, weight, V41_RMS_NORM_EPS
        )
        assert torch.equal(lr_out_res, lr_ref_res)
        assert torch.equal(lr_out_li, lr_ref_li)

    # skip_bf16=True must produce identical residual and MXFP8 outputs, and reject mxfp8=False.
    s_res, _, (s_q, s_sf) = mhc_post_collapse_norm(
        x_in, res, post, comb, pre, weight, V41_RMS_NORM_EPS, mxfp8=True, skip_bf16=True
    )
    assert torch.equal(s_res, out_res)
    assert torch.equal(s_q.view(torch.uint8), out_q.view(torch.uint8))
    assert torch.equal(s_sf[index], out_sf[index])
    if fold_kind == "plain" and num_tokens == 6:
        with pytest.raises(ValueError, match="skip_bf16"):
            mhc_post_collapse_norm(
                x_in, res, post, comb, pre, weight, V41_RMS_NORM_EPS, mxfp8=False, skip_bf16=True
            )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_res, cg_li, (cg_q, cg_sf) = mhc_post_collapse_norm(
            x_in, res, post, comb, pre, weight, V41_RMS_NORM_EPS, mxfp8=True
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_res, out_res)
    assert torch.equal(cg_li, out_li)
    assert torch.equal(cg_q.view(torch.uint8), out_q.view(torch.uint8))
    assert torch.equal(cg_sf[index], out_sf[index])


@requires_cuda
@pytest.mark.parametrize(
    ("m", "fold", "skip_bf16", "after_wait", "out_sq", "norm_eps", "backend"),
    [
        (32, "plane", True, False, False, V41_RMS_NORM_EPS, "tma"),
        (32, "shared_add", True, False, False, V41_RMS_NORM_EPS, "tma"),
        (32, "indexed", True, False, False, V41_RMS_NORM_EPS, "cluster"),
        (32, "weighted", True, False, False, V41_RMS_NORM_EPS, "cluster"),
        (32, "plane", False, False, False, V41_RMS_NORM_EPS, "cluster"),
        (32, "plane", True, True, False, V41_RMS_NORM_EPS, "cluster"),
        (32, "plane", True, False, True, V41_RMS_NORM_EPS, "cluster"),
        (128, "masked", False, True, False, V41_RMS_NORM_EPS, "tma"),
        (128, "two_round", False, False, False, V41_RMS_NORM_EPS, "tma"),
        (128, "masked", False, True, True, V41_RMS_NORM_EPS, "cute"),
        (128, "shared_add", False, False, False, V41_RMS_NORM_EPS, "tma"),
        # The TMA path requires at least the smallest normal FP32 epsilon.
        (128, "shared_add", False, False, False, 2.0**-127, "cute"),
        (128, "shared_add", False, False, False, 2.0**-126, "tma"),
    ],
)
@torch.inference_mode()
def test_sm103_mid_tma40_mhc_fold_accuracy_and_graph(
    m: int,
    fold: str,
    skip_bf16: bool,
    after_wait: bool,
    out_sq: bool,
    norm_eps: float,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check TMA dispatch and graph output accuracy for both residual-read orderings."""
    import triton
    import triton.language as tl

    _require_sm103_mhc()
    from tensorrt_llm._torch.modules.mhc import mhc_lowm

    if m == 128 and torch.cuda.get_device_properties().multi_processor_count < m:
        backend = "cute"
    hidden = V41_REAL_HIDDEN_SIZE
    x, res, post, comb, pre, weight = _split_inputs(m)
    plane = torch.randn(m, 6, hidden, dtype=torch.bfloat16, device=x.device) * 0.25
    x[0, :32].zero_()
    plane[0, :, :32].zero_()
    indices = scores = None
    if fold in ("indexed", "masked"):
        indices = torch.zeros((m, 6), device=x.device, dtype=torch.int64)
        indices[1, 1:] = -1
    if fold in ("weighted", "masked"):
        scores = torch.ones((m, 6), device=x.device, dtype=torch.float32)
    if scores is not None and fold == "masked":
        # Only slot zero contributes. Give masked slots a large, detectable value.
        plane[1, 1:, 0].fill_(8)
        scores[1, 0], plane[1, 0, 0], x[1, 0] = 0.5, 2.0, 0.0
        post[1].fill_(1)
        comb[1].zero_()
    if fold == "two_round":
        # BF16 rounds the routed sum to one before the shared operand cancels it.
        plane[2, :, 0].zero_()
        plane[2, 0, 0], plane[2, 1, 0], x[2, 0] = 1.0, 2.0**-8, -1.0
        post[2].fill_(1)
        comb[2].zero_()
    folded = (
        mhc_lowm.MoeSharedAdd(x, plane[:, 0].contiguous())
        if fold == "shared_add"
        else mhc_lowm.MoeCombinePlane(
            x, plane, indices, int(indices is not None), scores, single_round=fold != "two_round"
        )
    )
    res_input = res.clone()
    res_sq = torch.empty(m, dtype=torch.float32, device=x.device) if out_sq else None
    args = (post, comb, pre, weight, norm_eps)
    pdl = m == 32 or fold != "shared_add"

    def run(residual: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return mhc_lowm.mhc_post_collapse_norm(
            folded,
            residual,
            *args,
            mxfp8=pdl,
            skip_bf16=skip_bf16,
            out_sq_buf=res_sq,
            residual_after_wait=after_wait,
        )

    @triton.jit
    def write_residual(src, dst, size: tl.constexpr):
        tl.extra.cuda.gdc_launch_dependents()
        # Widen the overlap window. CUDA can also serialize the two launches.
        start = tl.extra.cuda.globaltimer()
        now = start
        while now - start < 100_000:
            now = tl.extra.cuda.globaltimer()
        offset = tl.program_id(0) * 32768 + tl.arange(0, 32768)
        tl.store(dst + offset, tl.load(src + offset, offset < size), offset < size)

    def produce() -> None:
        if after_wait:
            grid = (triton.cdiv(res.numel(), 32768),)
            # pyrefly: ignore [unexpected-keyword]
            write_residual[grid](res, res_input, res.numel(), launch_pdl=True)

    op = torch.ops.trtllm.mhc_post_collapse_norm_sm103
    with monkeypatch.context() as mp:
        mp.setattr(mhc_lowm, "get_env_enable_pdl", lambda: pdl)
        produce()
        kernels = profile_fn(lambda: run(res_input), warmup=0, iters=1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            produce()
            actual = run(res_input)
    pcn = [name for name in kernels if "mhcPcn" in name]
    if backend == "cute":
        assert not pcn
    elif backend == "cluster":
        assert len(pcn) == 1 and "mhcPcnClusterSm103Kernel<5120, 2, 320," in pcn[0], pcn
    else:
        parity = "true" if m == 128 else "false"
        tma = f"mhcPcnClusterSm103Kernel<5120, 1, 640, true, false, {str(pdl).lower()}, true, {parity}>"
        assert len(pcn) == 1 and tma in pcn[0], pcn

    res.mul_(0.5)
    # The original SM103 and CuTe paths have different denormal handling. Probe a full scale block.
    res[0, :, :32].fill_(2.0**-130)
    if res_sq is not None:
        res_sq.fill_(float("nan"))
    if after_wait:
        res_input.fill_(float("nan"))
    else:
        res_input.copy_(res)
    graph.replay()
    torch.cuda.synchronize()
    actual_sq = res_sq.clone() if res_sq is not None else None
    if actual_sq is not None:
        sq_ref = actual[0].float().flatten(1).square().sum(-1)
        torch.testing.assert_close(actual_sq, sq_ref, rtol=1e-5, atol=1e-4)
    if fold == "masked":
        row = actual[0][1, :, 0]
        torch.testing.assert_close(row, torch.ones_like(row), rtol=1e-2, atol=1e-5)
    if fold == "two_round":
        row = actual[0][2, :, 0]
        torch.testing.assert_close(row, torch.zeros_like(row), rtol=1e-2, atol=1e-5)

    with monkeypatch.context() as mp:
        if m == 32:
            mp.setattr(
                torch.ops.trtllm, "mhc_post_collapse_norm_sm103", lambda *a: op(*a[:-2], 2, a[-1])
            )
        else:
            mp.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: False)
        expected = run(res)
    materialized = 1 if skip_bf16 else 2
    for got, ref in zip(actual[:materialized], expected[:materialized]):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)
    if actual_sq is not None and res_sq is not None:
        torch.testing.assert_close(actual_sq, res_sq, rtol=1e-5, atol=1e-4)
    if pdl:
        actual_q, actual_scales = actual[2]
        expected_q, expected_scales = expected[2]
        assert_mxfp8_close(actual_q, actual_scales, expected_q, expected_scales)


@requires_cuda
def test_sm103_postmoe_fold_single_vs_two_round():
    """Two-round vs single-round BF16 fold preserves exact intermediate BF16 rounding semantics."""
    _require_sm103_mhc()
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeCombinePlane

    num_tokens, hidden = 12, V41_REAL_HIDDEN_SIZE
    _, res, post, comb, pre, weight = _split_inputs(num_tokens)
    res_zero = torch.zeros_like(res)
    post_one = torch.ones_like(post)
    comb_zero = torch.zeros_like(comb)

    # Distinguishing BF16 two-round case: routed=[1, 2**-8], shared=-1.
    # Two-round (default, single_round=False): bf16(1 + 2**-8) = 1.0, then 1.0 + (-1.0) = 0.0.
    # Single-round (single_round=True): fp32(1 + 2**-8 + (-1)) = 2**-8.
    shared_bf16 = torch.full((num_tokens, hidden), -1.0, device="cuda", dtype=torch.bfloat16)
    plane_bf16 = torch.zeros((num_tokens, 2, hidden), device="cuda", dtype=torch.bfloat16)
    plane_bf16[:, 0, :] = 1.0
    plane_bf16[:, 1, :] = 2.0**-8
    bf16_two = MoeCombinePlane(
        shared=shared_bf16,
        combine_plane=plane_bf16,
        topk_idx=None,
        num_experts=0,
        single_round=False,
    )
    bf16_one = MoeCombinePlane(
        shared=shared_bf16,
        combine_plane=plane_bf16,
        topk_idx=None,
        num_experts=0,
        single_round=True,
    )
    res_two, _ = mhc_post_collapse_norm(
        bf16_two, res_zero, post_one, comb_zero, pre, weight, V41_RMS_NORM_EPS
    )
    res_one, _ = mhc_post_collapse_norm(
        bf16_one, res_zero, post_one, comb_zero, pre, weight, V41_RMS_NORM_EPS
    )
    assert torch.equal(res_two[:, 0, :], torch.zeros_like(shared_bf16))
    assert torch.equal(
        res_one[:, 0, :], torch.full_like(shared_bf16, 2.0**-8, dtype=torch.bfloat16)
    )


@requires_cuda
def test_sm103_alt_hidden_and_pcn_guards(monkeypatch):
    """SM103 coef/PCN work at H=4096/7168; out_sq_buf fallback, fold dtype & op guards hold."""
    _require_sm103_mhc()
    from tensorrt_llm._torch.modules.mhc import mhc_lowm
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeSharedAdd

    for hidden in (4096, 7168):
        m = 16
        module = _build_mhc(hidden, seed=hidden % 97)
        residual = _residual(m, hidden, seed=hidden % 53)
        pre, post, comb = module.lagged_coefficients(residual)
        flat = residual.reshape(m, -1).double()
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + module.norm_eps)
        ref_pre, ref_post, ref_comb = module.split_sinkhorn(flat @ module.fn.double().t() * rstd)
        for got, want in zip((pre, post, comb), (ref_pre, ref_post, ref_comb)):
            torch.testing.assert_close(got.double(), want.reshape(got.shape), rtol=1e-5, atol=1e-6)

        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
        w = (torch.rand(hidden, device="cuda", dtype=torch.bfloat16) + 0.5).contiguous()
        sq_sm103 = torch.full((m,), -1.0, device="cuda", dtype=torch.float32)
        res_s, li_s = mhc_post_collapse_norm(
            x, residual, post, comb, pre, w, V41_RMS_NORM_EPS, out_sq_buf=sq_sm103
        )
        sq_fb = torch.full((m,), -1.0, device="cuda", dtype=torch.float32)
        with monkeypatch.context() as mp:
            mp.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: False)
            res_f, li_f = mhc_post_collapse_norm(
                x, residual, post, comb, pre, w, V41_RMS_NORM_EPS, out_sq_buf=sq_fb
            )
        assert torch.equal(res_s, res_f)
        _assert_bf16_within_one_ulp(li_s, li_f, f"pcn_h{hidden}")
        sq_ref = res_f.float().flatten(1).square().sum(-1)
        torch.testing.assert_close(sq_sm103, sq_ref, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(sq_fb, sq_ref, rtol=1e-5, atol=1e-4)

    # Strided out_sq_buf must preserve untouched storage elements and match across both paths,
    # while invalid dtype/rank/extent raises ValueError consistently.
    x5, res5, post5, comb5, pre5, w5 = _split_inputs(12)
    sq_store_s = torch.full((24,), -7.0, device="cuda", dtype=torch.float32)
    sq_store_f = torch.full((24,), -7.0, device="cuda", dtype=torch.float32)
    res_st_s, _ = mhc_post_collapse_norm(
        x5, res5, post5, comb5, pre5, w5, V41_RMS_NORM_EPS, out_sq_buf=sq_store_s[::2]
    )
    with monkeypatch.context() as mp:
        mp.setattr(mhc_lowm, "_sm103_mhc_supported", lambda: False)
        mhc_post_collapse_norm(
            x5, res5, post5, comb5, pre5, w5, V41_RMS_NORM_EPS, out_sq_buf=sq_store_f[::2]
        )
    sq_st_ref = res_st_s.float().flatten(1).square().sum(-1)
    torch.testing.assert_close(sq_store_s[::2], sq_st_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(sq_store_f[::2], sq_st_ref, rtol=1e-5, atol=1e-4)
    assert torch.all(sq_store_s[1::2] == -7.0) and torch.all(sq_store_f[1::2] == -7.0)
    for bad_buf in (
        torch.empty((12,), device="cuda", dtype=torch.bfloat16),
        torch.empty((12, 1), device="cuda", dtype=torch.float32),
        torch.empty((11,), device="cuda", dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="out_sq_buf"):
            mhc_post_collapse_norm(
                x5, res5, post5, comb5, pre5, w5, V41_RMS_NORM_EPS, out_sq_buf=bad_buf
            )

    # Padded routing scores ([2, 3] for topk=2) and unrouted NaN slots must not leak into finalize().
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeCombinePlane

    x2, res2, post2, comb2, pre2, w2 = _split_inputs(2)
    plane_bf16_pad = (
        torch.randn(2, 2, V41_REAL_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) * 0.25
    )
    scores_pad = torch.tensor(
        [[0.3, 0.7, 99.0], [0.8, 0.2, -55.0]], device="cuda", dtype=torch.float32
    )
    mcp_sc = MoeCombinePlane(
        shared=x2,
        combine_plane=plane_bf16_pad,
        topk_idx=None,
        num_experts=0,
        topk_score=scores_pad,
        single_round=True,
    )
    res_sc_s, _ = mhc_post_collapse_norm(mcp_sc, res2, post2, comb2, pre2, w2, V41_RMS_NORM_EPS)
    res_sc_ref, _ = mhc_post_collapse_norm(
        mcp_sc.finalize(), res2, post2, comb2, pre2, w2, V41_RMS_NORM_EPS
    )
    assert torch.equal(res_sc_s, res_sc_ref)

    # Unrouted NaN slot masked by torch.where (not multiply) must produce finite output matching SM103.
    plane_nan = plane_bf16_pad.clone()
    plane_nan[0, 1, :] = float("nan")
    idx_pad = torch.tensor([[0, -1, 5], [3, 4, -1]], device="cuda", dtype=torch.int32)
    mcp_nan = MoeCombinePlane(
        shared=x2, combine_plane=plane_nan, topk_idx=idx_pad, num_experts=384, single_round=False
    )
    fin_nan = mcp_nan.finalize()
    assert torch.isfinite(fin_nan).all()
    res_nan_s, li_nan_s = mhc_post_collapse_norm(
        mcp_nan, res2, post2, comb2, pre2, w2, V41_RMS_NORM_EPS
    )
    res_nan_r, li_nan_r = mhc_post_collapse_norm(
        fin_nan, res2, post2, comb2, pre2, w2, V41_RMS_NORM_EPS
    )
    assert torch.equal(res_nan_s, res_nan_r)
    assert torch.equal(li_nan_s, li_nan_r)

    # Strided BF16 combine plane (non-unit inner stride) must finalize cleanly.
    wide_bf16 = torch.randn(2, 2, V41_REAL_HIDDEN_SIZE * 2, device="cuda", dtype=torch.bfloat16)
    strided_bf16 = wide_bf16[:, :, ::2]
    assert strided_bf16.stride(-1) == 2
    mcp_strided = MoeCombinePlane(
        shared=x2, combine_plane=strided_bf16, topk_idx=None, num_experts=0, single_round=True
    )
    expected_strided = (strided_bf16.float().sum(1) + x2.float()).to(torch.bfloat16)
    assert torch.equal(mcp_strided.finalize(), expected_strided)

    # Non-bf16 MoeSharedAdd.routed must be rejected cleanly instead of misreading bytes.
    routed_fp32 = torch.randn(12, V41_REAL_HIDDEN_SIZE, device="cuda", dtype=torch.float32)
    sa_fp32 = MoeSharedAdd(shared=x5, routed=routed_fp32)
    with pytest.raises(ValueError, match="MoeSharedAdd.routed"):
        mhc_post_collapse_norm(sa_fp32, res5, post5, comb5, pre5, w5, V41_RMS_NORM_EPS)

    # Direct mhc_post_collapse_norm_sm103 op must reject misaligned x, null foldScoresAddr, and foldTopk > 32.
    x_mis = torch.cat([x5.reshape(-1)[:1], x5.reshape(-1)])[1:].view_as(x5)
    assert x_mis.data_ptr() % 32 != 0
    res5_flat = res5.reshape(12, -1).contiguous()
    post5_c = post5.reshape(12, 4).float().contiguous()
    comb5_c = comb5.reshape(12, 16).float().contiguous()
    pre5_c = pre5.reshape(12, 4).float().contiguous()
    w5_c = w5.contiguous()
    with pytest.raises(RuntimeError, match="32-byte aligned"):
        _call_pcn_sm103(
            x_mis,
            res5_flat,
            post5_c,
            comb5_c,
            pre5_c,
            w5_c,
            torch.empty_like(res5_flat),
            torch.empty_like(x5),
        )
    with pytest.raises(RuntimeError, match="foldScoresAddr"):
        _call_pcn_sm103(
            x5.contiguous(),
            res5_flat,
            post5_c,
            comb5_c,
            pre5_c,
            w5_c,
            torch.empty_like(res5_flat),
            torch.empty_like(x5),
            fold_rows_addr=x5.data_ptr(),
            plane_row_bytes=V41_REAL_HIDDEN_SIZE * 2,
            plane_k_bytes=V41_REAL_HIDDEN_SIZE * 2,
            fold_mode=1,
            fold_topk=1,
            fold_has_scores=True,
        )
    with pytest.raises(RuntimeError, match="foldTopk"):
        _call_pcn_sm103(
            x5.contiguous(),
            res5_flat,
            post5_c,
            comb5_c,
            pre5_c,
            w5_c,
            torch.empty_like(res5_flat),
            torch.empty_like(x5),
            fold_rows_addr=x5.data_ptr(),
            plane_row_bytes=V41_REAL_HIDDEN_SIZE * 2,
            plane_k_bytes=V41_REAL_HIDDEN_SIZE * 2,
            fold_mode=1,
            fold_topk=33,
        )


@requires_cuda
def test_sm103_v256_quant_and_fused_qnorm_swa_exact(monkeypatch):
    """SM103 256-bit NVFP4/MXFP8 quantizers and fused Q-Norm+SWA match generic refs bit-for-bit."""
    _require_sm103_mhc()
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import projection as csa2_proj
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import RowTransform
    from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import store_rows

    torch.manual_seed(53)
    scale = torch.tensor([21.0], device="cuda", dtype=torch.float32)

    def _offset_16b_contiguous(t: torch.Tensor) -> torch.Tensor:
        """Contiguous view at 16-byte offset (% 32 == 16) that bypasses the 32-byte SM103 gate."""
        buf = torch.empty(t.numel() + 8, device=t.device, dtype=t.dtype)
        view = buf[8:].view_as(t)
        view.copy_(t)
        assert view.is_contiguous() and view.data_ptr() % 32 == 16
        return view

    # 1. Independent generic CUDA kernel parity for fp4_quantize & mxfp8_quantize at M=301
    #    (M % 128 != 0, covering zero-filled padding SF rows) across K in (1280, 5120, 7168),
    #    including non-finite NaN blocks (scale 0x7F) and huge-magnitude UE8M0-254 blocks.
    for k_dim in (1280, 5120, 7168):
        x_k = torch.randn(301, k_dim, device="cuda", dtype=torch.bfloat16)
        if k_dim == 1280:
            x_k[0, 3] = float("nan")
            x_k[1, :32] = 0.0
            x_k[2, :32] = torch.finfo(torch.bfloat16).max
        q4_sm103, sf4_sm103 = torch.ops.trtllm.fp4_quantize(x_k, scale, 16, False, True)
        # sm_budget(..., 1) forces reservedSms=1 -> generic invokeFP4Quantization.
        q4_gen, sf4_gen = torch.ops.trtllm.fp4_quantize.sm_budget(x_k, scale, 16, False, True, 1)
        assert torch.equal(q4_sm103.view(torch.uint8), q4_gen.view(torch.uint8))
        assert torch.equal(
            sf4_sm103.view(torch.uint8).flatten(), sf4_gen.view(torch.uint8).flatten()
        )

        q8_sm103, sf8_sm103 = torch.ops.trtllm.mxfp8_quantize(x_k, True)
        # 16-byte offset fails the 32-byte SM103 gate -> generic invokeMxFp8Quantization.
        q8_gen, sf8_gen = torch.ops.trtllm.mxfp8_quantize(_offset_16b_contiguous(x_k), True)
        assert torch.equal(q8_sm103.view(torch.uint8), q8_gen.view(torch.uint8))
        assert torch.equal(
            sf8_sm103.view(torch.uint8).flatten(), sf8_gen.view(torch.uint8).flatten()
        )

    # 2. 256-bit MXFP8 quantize and 1280-wide RMSNorm+MXFP8 at both M=1024 (wpc=4) and M=8200
    #    (>= 8192, M % 128 != 0, wpc=2) vs independent Triton fallback.
    w_q = (torch.rand(1280, device="cuda", dtype=torch.bfloat16) + 0.5).contiguous()
    m = 1024
    x_q = torch.randn(m, 1280, device="cuda", dtype=torch.bfloat16)
    x_h = torch.randn(m, V41_REAL_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    q8, sf8 = csa2_proj.mxfp8_quantize_rows(x_h)
    rn_bf16, rn_q8, rn_sf8 = csa2_proj.rms_norm_mxfp8(x_q, w_q, 1e-6, normalized=True)
    _, rn_q8_only, rn_sf8_only = csa2_proj.rms_norm_mxfp8(x_q, w_q, 1e-6, normalized=False)
    x_q_8k = torch.randn(8200, 1280, device="cuda", dtype=torch.bfloat16)
    rn8k_bf16, rn8k_q8, rn8k_sf8 = csa2_proj.rms_norm_mxfp8(x_q_8k, w_q, 1e-6, normalized=True)
    with monkeypatch.context() as mp:
        mp.setenv("TRTLLM_CSA2_DISABLE_SM103_INDEXER", "1")
        assert not csa2_proj._sm103_norm_quant_supported(x_q_8k.device)
        mp.setattr(
            torch.ops.trtllm,
            "mhc_rms_norm_mxfp8_1280_sm103",
            lambda *args: pytest.fail("SM103 RMSNorm must be disabled"),
        )
        triton_q8, triton_sf8 = csa2_proj.mxfp8_quantize_rows(x_h)
        triton_rn_bf16, triton_rn_q8, triton_rn_sf8 = csa2_proj.rms_norm_mxfp8(
            x_q, w_q, 1e-6, normalized=True
        )
        triton_8k_bf16, triton_8k_q8, triton_8k_sf8 = csa2_proj.rms_norm_mxfp8(
            x_q_8k, w_q, 1e-6, normalized=True
        )
    assert torch.equal(q8.view(torch.uint8), triton_q8.view(torch.uint8))
    assert torch.equal(sf8.view(torch.uint8).flatten(), triton_sf8.view(torch.uint8).flatten())
    assert rn_bf16 is not None and rn_q8 is not None and rn_sf8 is not None
    assert rn_q8_only is not None and rn_sf8_only is not None
    assert triton_rn_bf16 is not None and triton_rn_q8 is not None and triton_rn_sf8 is not None
    assert torch.equal(rn_bf16.view(torch.uint8), triton_rn_bf16.view(torch.uint8))
    assert torch.equal(rn_q8.view(torch.uint8), triton_rn_q8.view(torch.uint8))
    assert torch.equal(rn_sf8.view(torch.uint8), triton_rn_sf8.view(torch.uint8))
    assert torch.equal(rn_q8_only.view(torch.uint8), triton_rn_q8.view(torch.uint8))
    assert torch.equal(rn_sf8_only.view(torch.uint8), triton_rn_sf8.view(torch.uint8))
    assert rn8k_bf16 is not None and rn8k_q8 is not None and rn8k_sf8 is not None
    assert triton_8k_bf16 is not None and triton_8k_q8 is not None and triton_8k_sf8 is not None
    assert torch.equal(rn8k_bf16.view(torch.uint8), triton_8k_bf16.view(torch.uint8))
    assert torch.equal(rn8k_q8.view(torch.uint8), triton_8k_q8.view(torch.uint8))
    assert torch.equal(rn8k_sf8.view(torch.uint8), triton_8k_sf8.view(torch.uint8))

    for source in (x_q_8k, _offset_16b_contiguous(x_q_8k)):
        omitted, values, scales = csa2_proj.rms_norm_mxfp8(source, w_q, 1e-6, normalized=False)
        assert omitted is None and values is not None and scales is not None
        assert torch.equal(values.view(torch.uint8), triton_8k_q8.view(torch.uint8))
        assert torch.equal(scales.view(torch.uint8), triton_8k_sf8.view(torch.uint8))

    # 4. Misaligned / undersized direct-op checks and fallback routing.
    x_mis = torch.randn(128, 256 + 8, device="cuda", dtype=torch.bfloat16)[:, 8:]
    with pytest.raises(RuntimeError, match="32-byte aligned"):
        torch.ops.trtllm.mhc_mxfp8_quantize_v256_sm103(
            x_mis,
            torch.empty((128, 256), device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty(128 * 8, device="cuda", dtype=torch.uint8),
            False,
        )
    x_ok = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    sf_unaligned = torch.empty(128 * 8 + 1, device="cuda", dtype=torch.uint8)[1:]
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        torch.ops.trtllm.mhc_mxfp8_quantize_v256_sm103(
            x_ok,
            torch.empty((128, 256), device="cuda", dtype=torch.float8_e4m3fn),
            sf_unaligned,
            False,
        )
    w_q_unaligned = torch.cat([w_q[:1], w_q])[1:]
    assert w_q_unaligned.data_ptr() % 16 != 0
    ua_bf16, ua_q8, ua_sf8 = csa2_proj.rms_norm_mxfp8(x_q, w_q_unaligned, 1e-6, normalized=True)
    assert ua_bf16 is not None and ua_q8 is not None and ua_sf8 is not None
    assert torch.equal(ua_bf16.view(torch.uint8), rn_bf16.view(torch.uint8))
    assert torch.equal(ua_q8.view(torch.uint8), rn_q8.view(torch.uint8))
    assert torch.equal(ua_sf8.view(torch.uint8), rn_sf8.view(torch.uint8))
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops.trtllm.mhc_rms_norm_mxfp8_1280_sm103(
            x_q, w_q_unaligned, None, rn_q8, rn_sf8, 1e-6, False
        )
    short_q = torch.empty((1, 1280), device="cuda", dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="M \\* 1280"):
        torch.ops.trtllm.mhc_rms_norm_mxfp8_1280_sm103(x_q, w_q, None, short_q, rn_sf8, 1e-6, False)

    # 5. Fused Q-Norm (1280) + MXFP8 + SWA (512) scatter at both M=1024 (splitRole=True) and
    #    M=2100 (> 2048, M % 128 != 0, splitRole=False 2-warp/CTA branch) vs store_rows.
    kv_w = (torch.rand(512, device="cuda", dtype=torch.bfloat16) + 0.5).contiguous()
    kv_w_unaligned = torch.cat([kv_w[:1], kv_w])[1:]
    sentinel = 0xA5
    for m_swa in (1024, 2100):
        comb = torch.randn(m_swa, 1792, device="cuda", dtype=torch.bfloat16)
        positions = torch.randint(0, m_swa, (m_swa,), device="cuda", dtype=torch.int32)
        angles = torch.randn(m_swa, 32, device="cuda", dtype=torch.float32)
        cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
        pool_rows = m_swa + 16
        swa_pool = torch.full((pool_rows, 528), sentinel, device="cuda", dtype=torch.uint8)
        ref_swa_pool = swa_pool.clone()
        swa_slots = torch.randperm(pool_rows, device="cuda", dtype=torch.int64)[:m_swa]
        swa_slots[::37] = -1

        if m_swa == 1024:
            assert (
                csa2_proj.fused_qnorm_mxfp8_swa_scatter(
                    comb, w_q_unaligned, 1e-6, kv_w, 1e-6, positions, cos_sin, swa_pool, swa_slots
                )
                is None
            )
            assert (
                csa2_proj.fused_qnorm_mxfp8_swa_scatter(
                    comb, w_q, 1e-6, kv_w_unaligned, 1e-6, positions, cos_sin, swa_pool, swa_slots
                )
                is None
            )

        fused_res = csa2_proj.fused_qnorm_mxfp8_swa_scatter(
            comb, w_q, 1e-6, kv_w, 1e-6, positions, cos_sin, swa_pool, swa_slots
        )
        assert fused_res is not None
        fq, fsf = fused_res
        _, sq, ssf = csa2_proj.rms_norm_mxfp8(comb[:, :1280], w_q, 1e-6, normalized=False)
        assert sq is not None and ssf is not None
        assert torch.equal(fq.view(torch.uint8), sq.view(torch.uint8))
        assert torch.equal(fsf.view(torch.uint8), ssf.view(torch.uint8))

        store_rows(
            ref_swa_pool,
            swa_slots,
            comb[:, 1280:],
            "swa",
            RowTransform(norm=(kv_w, 1e-6), rope=(positions, cos_sin, 64)),
        )
        assert torch.equal(swa_pool, ref_swa_pool)
        written = torch.zeros(pool_rows, device="cuda", dtype=torch.bool)
        valid_slots = swa_slots[swa_slots >= 0]
        written[valid_slots] = True
        assert torch.all(swa_pool[~written] == sentinel)

        # Out-of-range RoPE positions (exact boundaries `m_swa` and `-1`) must skip SWA publication
        # in both small-batch (1024) and large-batch (2100) specializations, while adjacent valid
        # position `m_swa - 1` must still match standalone scatter bit-for-bit.
        untouched = (~written).nonzero().reshape(-1)
        s0, s1, s2 = (
            int(untouched[0].item()),
            int(untouched[1].item()),
            int(untouched[2].item()),
        )
        oob_pool = torch.full((pool_rows, 528), sentinel, device="cuda", dtype=torch.uint8)
        oob_pos = positions.clone()
        oob_pos[0] = m_swa
        oob_pos[1] = -1
        oob_pos[2] = m_swa - 1
        oob_slots = swa_slots.clone()
        oob_slots[0] = s0
        oob_slots[1] = s1
        oob_slots[2] = s2
        assert (
            csa2_proj.fused_qnorm_mxfp8_swa_scatter(
                comb, w_q, 1e-6, kv_w, 1e-6, oob_pos, cos_sin, oob_pool, oob_slots
            )
            is not None
        )
        assert torch.all(oob_pool[s0] == sentinel)
        assert torch.all(oob_pool[s1] == sentinel)
        ref_edge_pool = torch.full((pool_rows, 528), sentinel, device="cuda", dtype=torch.uint8)
        store_rows(
            ref_edge_pool,
            torch.tensor([s2], device="cuda", dtype=torch.int64),
            comb[2:3, 1280:],
            "swa",
            RowTransform(norm=(kv_w, 1e-6), rope=(oob_pos[2:3], cos_sin, 64)),
        )
        assert torch.equal(oob_pool[s2], ref_edge_pool[s2])


@requires_cuda
def test_sm103_mega_mhc_fused_skip_bf16_and_cuda_graph(monkeypatch):
    """Upstream mega_mhc skip_bf16=True omits y_bf16 on SM100/103/107, matches MXFP8 & CG replays."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("mega_mhc runs on SM100/SM103/SM107 GPUs")
    orig_mega = mhc_cuda._get_mega_mhc()
    if orig_mega is None:
        pytest.skip("DeepGEMM mega_mhc not available")
    seen_y_bf16: list[bool] = []

    def spy_mega(*args, **kwargs):
        y_bf16 = kwargs["y_bf16"] if "y_bf16" in kwargs else args[6]
        seen_y_bf16.append(y_bf16 is not None)
        return orig_mega(*args, **kwargs)

    monkeypatch.setattr(mhc_cuda, "_get_mega_mhc", lambda: spy_mega)
    num_tokens = 1024
    hidden = V41_REAL_HIDDEN_SIZE
    module_prev = _build_mhc(hidden, seed=0)
    module = _build_mhc(hidden, seed=2)
    res_prev = _residual(num_tokens, hidden, seed=1)
    x_prev = _residual(num_tokens, hidden, seed=4)[:, 0, :].contiguous()
    _, post_prev, comb_prev = module_prev.hc_coeffs(res_prev)
    pre_ext = module_prev.hc_coeffs(_residual(num_tokens, hidden, seed=3))[0]
    norm_w = (torch.rand(hidden, device="cuda") + 0.5).bfloat16()

    with pytest.raises(ValueError, match="skip_bf16"):
        module.fused_hc_lagged(
            x_prev,
            res_prev,
            post_prev,
            comb_prev,
            pre_ext,
            norm_weight=norm_w,
            norm_eps=1e-6,
            mxfp8=False,
            skip_bf16=True,
        )

    seen_y_bf16.clear()
    plain = module.fused_hc_lagged(
        x_prev, res_prev, post_prev, comb_prev, pre_ext, norm_weight=norm_w, norm_eps=1e-6
    )
    assert seen_y_bf16 and all(seen_y_bf16)
    seen_y_bf16.clear()
    *s_out, (s_q8, s_sf8) = module.fused_hc_lagged(
        x_prev,
        res_prev,
        post_prev,
        comb_prev,
        pre_ext,
        norm_weight=norm_w,
        norm_eps=1e-6,
        mxfp8=True,
        skip_bf16=True,
    )
    assert seen_y_bf16 == [False]
    assert torch.equal(s_out[0], plain[0])
    for got, want in zip(s_out[1:4], plain[1:4]):
        assert torch.equal(got, want)
    ref_q8, ref_sf8 = torch.ops.trtllm.mxfp8_quantize(plain[4], True)
    assert torch.equal(s_q8.view(torch.uint8), ref_q8.view(torch.uint8))
    assert torch.equal(s_sf8.view(torch.uint8).flatten(), ref_sf8.view(torch.uint8).flatten())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        module.fused_hc_lagged(
            x_prev,
            res_prev,
            post_prev,
            comb_prev,
            pre_ext,
            norm_weight=norm_w,
            norm_eps=1e-6,
            mxfp8=True,
            skip_bf16=True,
        )
        seen_y_bf16.clear()
        with torch.cuda.graph(graph, stream=stream):
            *cg_out, (cg_q8, cg_sf8) = module.fused_hc_lagged(
                x_prev,
                res_prev,
                post_prev,
                comb_prev,
                pre_ext,
                norm_weight=norm_w,
                norm_eps=1e-6,
                mxfp8=True,
                skip_bf16=True,
            )
    assert seen_y_bf16 and not any(seen_y_bf16)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_out[0], s_out[0])
    assert torch.equal(cg_q8.view(torch.uint8), s_q8.view(torch.uint8))
    assert torch.equal(cg_sf8.view(torch.uint8), s_sf8.view(torch.uint8))


@requires_cuda
def test_sm103_ops_non_current_cuda_device():
    """All SM103 wrappers and quantizer dispatches set CUDAGuard on device-1 tensors when device 0 is active."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires at least 2 CUDA devices")
    dev1 = torch.device("cuda:1")
    orig_dev = torch.cuda.current_device()
    try:
        with torch.cuda.device(dev1):
            _require_sm103_mhc()
            torch.manual_seed(77)
            m, hidden = 12, V41_REAL_HIDDEN_SIZE
            res_flat = torch.randn(m, 4 * hidden, device=dev1, dtype=torch.bfloat16) * 0.25
            coef_w = torch.randn(24, 4 * hidden, device=dev1, dtype=torch.float32) * 0.02
            coef_scale = torch.tensor([0.5, 0.5, 0.5], device=dev1, dtype=torch.float32)
            coef_base = torch.zeros(24, device=dev1, dtype=torch.float32)
            pre_ref = torch.empty((m, 4), device=dev1, dtype=torch.float32)
            post_ref = torch.empty((m, 4), device=dev1, dtype=torch.float32)
            comb_ref = torch.empty((m, 16), device=dev1, dtype=torch.float32)
            torch.ops.trtllm.mhc_coef_sm103(
                res_flat,
                coef_w,
                coef_scale,
                coef_base,
                pre_ref,
                post_ref,
                comb_ref,
                20,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                False,
                False,
            )

            x = torch.randn(m, hidden, device=dev1, dtype=torch.bfloat16) * 0.25
            norm_w = (torch.rand(hidden, device=dev1, dtype=torch.float32) + 0.5).to(torch.bfloat16)
            res_out_ref = torch.empty_like(res_flat)
            li_ref = torch.empty_like(x)
            _call_pcn_sm103(
                x,
                res_flat,
                post_ref,
                comb_ref,
                pre_ref,
                norm_w,
                res_out_ref,
                li_ref,
                cluster_size=5,
            )

            m_q = 128
            xq = torch.randn(m_q, 1280, device=dev1, dtype=torch.bfloat16) * 0.25
            wq = (torch.rand(1280, device=dev1) + 0.5).to(torch.bfloat16)
            gs = torch.tensor([2.5], device=dev1, dtype=torch.float32)
            q_out_ref = torch.empty((m_q, 1280), device=dev1, dtype=torch.uint8)
            sf_out_ref = torch.empty((m_q * 40,), device=dev1, dtype=torch.uint8)
            torch.ops.trtllm.mhc_rms_norm_mxfp8_1280_sm103(
                xq, wq, None, q_out_ref, sf_out_ref, 1e-6, False
            )

            comb_swa = torch.randn(m_q, 1792, device=dev1, dtype=torch.bfloat16) * 0.25
            kv_w = (torch.rand(512, device=dev1) + 0.5).to(torch.bfloat16)
            positions = torch.arange(m_q, device=dev1, dtype=torch.int32)
            cos_sin = torch.randn(m_q, 64, device=dev1, dtype=torch.float32)
            swa_slots = torch.arange(m_q, device=dev1, dtype=torch.int64)
            swa_pool_ref = torch.zeros((m_q, 528), device=dev1, dtype=torch.uint8)
            fq_ref = torch.empty((m_q, 1280), device=dev1, dtype=torch.uint8)
            fsf_ref = torch.empty((m_q * 40,), device=dev1, dtype=torch.uint8)
            torch.ops.trtllm.mhc_fused_qnorm_mxfp8_swa_scatter_sm103(
                comb_swa,
                wq,
                fq_ref,
                fsf_ref,
                kv_w,
                positions,
                cos_sin,
                swa_pool_ref,
                swa_slots,
                1e-6,
                1e-6,
                False,
            )

            mq_ref = torch.empty((m_q, 1280), device=dev1, dtype=torch.uint8)
            msf_ref = torch.empty((m_q * 40,), device=dev1, dtype=torch.uint8)
            torch.ops.trtllm.mhc_mxfp8_quantize_v256_sm103(xq, mq_ref, msf_ref, False)
            fp4_q_ref, fp4_sf_ref = torch.ops.trtllm.fp4_quantize(xq, gs, 16, False, True)
            mx8_q_ref, mx8_sf_ref = torch.ops.trtllm.mxfp8_quantize(xq, True)
            torch.cuda.synchronize(dev1)

            pre_got = torch.empty_like(pre_ref)
            post_got = torch.empty_like(post_ref)
            comb_got = torch.empty_like(comb_ref)
            res_out_got = torch.empty_like(res_out_ref)
            li_got = torch.empty_like(li_ref)
            q_out_got = torch.empty_like(q_out_ref)
            sf_out_got = torch.empty_like(sf_out_ref)
            swa_pool_got = torch.zeros_like(swa_pool_ref)
            fq_got = torch.empty_like(fq_ref)
            fsf_got = torch.empty_like(fsf_ref)
            mq_got = torch.empty_like(mq_ref)
            msf_got = torch.empty_like(msf_ref)
            stream1 = torch.cuda.Stream(device=dev1)

        # Make stream1 the current stream on device 1, then switch active device back to device 0.
        with torch.cuda.stream(stream1):
            torch.cuda.set_device(0)
            assert torch.cuda.current_device() == 0
            assert torch.cuda.current_stream(dev1) == stream1

            torch.ops.trtllm.mhc_coef_sm103(
                res_flat,
                coef_w,
                coef_scale,
                coef_base,
                pre_got,
                post_got,
                comb_got,
                20,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                False,
                False,
            )
            _call_pcn_sm103(
                x,
                res_flat,
                post_got,
                comb_got,
                pre_got,
                norm_w,
                res_out_got,
                li_got,
                cluster_size=5,
            )
            torch.ops.trtllm.mhc_rms_norm_mxfp8_1280_sm103(
                xq, wq, None, q_out_got, sf_out_got, 1e-6, False
            )
            torch.ops.trtllm.mhc_fused_qnorm_mxfp8_swa_scatter_sm103(
                comb_swa,
                wq,
                fq_got,
                fsf_got,
                kv_w,
                positions,
                cos_sin,
                swa_pool_got,
                swa_slots,
                1e-6,
                1e-6,
                False,
            )
            torch.ops.trtllm.mhc_mxfp8_quantize_v256_sm103(xq, mq_got, msf_got, False)
            fp4_q_got, fp4_sf_got = torch.ops.trtllm.fp4_quantize(xq, gs, 16, False, True)
            mx8_q_got, mx8_sf_got = torch.ops.trtllm.mxfp8_quantize(xq, True)
            assert torch.cuda.current_device() == 0

        stream1.synchronize()
        assert torch.equal(pre_got, pre_ref)
        assert torch.equal(post_got, post_ref)
        assert torch.equal(comb_got, comb_ref)
        assert torch.equal(res_out_got, res_out_ref)
        assert torch.equal(li_got, li_ref)
        assert torch.equal(q_out_got, q_out_ref)
        assert torch.equal(sf_out_got, sf_out_ref)
        assert torch.equal(fq_got, fq_ref)
        assert torch.equal(fsf_got, fsf_ref)
        assert torch.equal(swa_pool_got, swa_pool_ref)
        assert torch.equal(mq_got, mq_ref)
        assert torch.equal(msf_got, msf_ref)
        assert torch.equal(fp4_q_got.view(torch.uint8), fp4_q_ref.view(torch.uint8))
        assert torch.equal(fp4_sf_got.view(torch.uint8), fp4_sf_ref.view(torch.uint8))
        assert torch.equal(mx8_q_got.view(torch.uint8), mx8_q_ref.view(torch.uint8))
        assert torch.equal(mx8_sf_got.view(torch.uint8), mx8_sf_ref.view(torch.uint8))
    finally:
        torch.cuda.set_device(orig_dev)


# ---------------------------------------------------------------------------
# Low-level pre_mapping pipeline benchmark: DG / DG-s16 / FMA
# ---------------------------------------------------------------------------

HC_MULT = 4
HIDDEN_SIZE = 4096
_N = HC_MULT * (HC_MULT + 1 + 1)  # 24
_K = HC_MULT * HIDDEN_SIZE  # 16384
_NUM_SPLITS = 16
_SINKHORN_REPEAT = 20


def _try_import_backends():
    """Return (tf32_hc_prenorm_gemm|None, mhc_gemm_rms_fma_cuda|None,
    mhc_big_fuse_cuda|None)."""
    tf32_hc_prenorm_gemm = None
    try:
        from deep_gemm import tf32_hc_prenorm_gemm
    except ImportError:
        try:
            from tensorrt_llm.deep_gemm import tf32_hc_prenorm_gemm
        except ImportError:
            pass

    mhc_gemm_rms_fma_cuda = mhc_big_fuse_cuda = None
    try:
        from tensorrt_llm._torch.modules.mhc.mhc_cuda import (
            mhc_big_fuse_cuda,
            mhc_gemm_rms_fma_cuda,
        )
    except Exception:
        pass

    return (
        tf32_hc_prenorm_gemm,
        mhc_gemm_rms_fma_cuda,
        mhc_big_fuse_cuda,
    )


def run_bench_pre_mapping(M: int) -> dict:
    """Low-level kernel benchmark for one M: profiles GEMM + BigFuse per backend.
    Returns dict like {"DG": (gemm_us, fuse_us), "FMA": (...), ...}.
    """
    device = "cuda"
    (
        tf32_hc_prenorm_gemm,
        mhc_gemm_rms_fma_cuda,
        mhc_big_fuse_cuda,
    ) = _try_import_backends()

    w_nk = torch.randn(_N, _K, dtype=torch.float32, device=device) * 0.01
    hc_scale = torch.randn(3, dtype=torch.float32, device=device)
    hc_base = torch.randn(_N, dtype=torch.float32, device=device)
    x = (torch.randn(M, _K, dtype=torch.float32, device=device) * 0.01).bfloat16()
    residual = (
        torch.randn(M, HC_MULT, HIDDEN_SIZE, dtype=torch.float32, device=device) / HIDDEN_SIZE
    ).bfloat16()

    times = {}

    if tf32_hc_prenorm_gemm is not None and mhc_big_fuse_cuda is not None:
        y = torch.empty(M, _N, dtype=torch.float32, device=device)
        r = torch.empty(M, dtype=torch.float32, device=device)
        pm = torch.empty(M, HC_MULT, dtype=torch.float32, device=device)
        cm = torch.empty(M, HC_MULT * HC_MULT, dtype=torch.float32, device=device)
        li = torch.empty(M, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

        def dg_fn():
            tf32_hc_prenorm_gemm(x, w_nk, y, r)
            mhc_big_fuse_cuda(
                y,
                r,
                residual,
                hc_scale,
                hc_base,
                pm,
                cm,
                li,
                M,
                _K,
                HIDDEN_SIZE,
                1e-6,
                1e-6,
                1e-6,
                1.0,
                _SINKHORN_REPEAT,
                num_splits=1,
            )

        t = profile_fn(dg_fn)
        times["DG"] = (sum_kernel_times(t, ["hc_prenorm_gemm"]), sum_kernel_times(t, ["BigFuse"]))

        y_s = torch.empty(_NUM_SPLITS, M, _N, dtype=torch.float32, device=device)
        r_s = torch.empty(_NUM_SPLITS, M, dtype=torch.float32, device=device)
        pm_s = torch.empty(M, HC_MULT, dtype=torch.float32, device=device)
        cm_s = torch.empty(M, HC_MULT * HC_MULT, dtype=torch.float32, device=device)
        li_s = torch.empty(M, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

        def dg_s16_fn():
            tf32_hc_prenorm_gemm(x, w_nk, y_s, r_s, num_splits=_NUM_SPLITS)
            mhc_big_fuse_cuda(
                y_s,
                r_s,
                residual,
                hc_scale,
                hc_base,
                pm_s,
                cm_s,
                li_s,
                M,
                _K,
                HIDDEN_SIZE,
                1e-6,
                1e-6,
                1e-6,
                1.0,
                _SINKHORN_REPEAT,
                num_splits=_NUM_SPLITS,
            )

        t = profile_fn(dg_s16_fn)
        times["DG-s16"] = (
            sum_kernel_times(t, ["hc_prenorm_gemm"]),
            sum_kernel_times(t, ["BigFuse"]),
        )

    if mhc_gemm_rms_fma_cuda is not None and mhc_big_fuse_cuda is not None:
        pm_f = torch.empty(M, HC_MULT, dtype=torch.float32, device=device)
        cm_f = torch.empty(M, HC_MULT * HC_MULT, dtype=torch.float32, device=device)
        li_f = torch.empty(M, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

        def fma_fn():
            y_f, r_f = mhc_gemm_rms_fma_cuda(x, None, M, _N, _K, w_t=w_nk)
            mhc_big_fuse_cuda(
                y_f,
                r_f,
                residual,
                hc_scale,
                hc_base,
                pm_f,
                cm_f,
                li_f,
                M,
                _K,
                HIDDEN_SIZE,
                1e-6,
                1e-6,
                1e-6,
                1.0,
                _SINKHORN_REPEAT,
                num_splits=1,
            )

        t = profile_fn(fma_fn)
        times["FMA"] = (sum_kernel_times(t, ["GemmSqrsumFma"]), sum_kernel_times(t, ["BigFuse"]))

    return times


def _print_bench_timing_table(bench_entries: dict):
    """Print the pre_mapping pipeline (GEMM + BigFuse) benchmark table."""
    if not bench_entries:
        return
    all_cols = []
    for v in bench_entries.values():
        for c in v:
            if c not in all_cols:
                all_cols.append(c)
    print("\nPRE_MAPPING PIPELINE (GEMM + BigFuse)")
    header = f"  {'M':>6s}"
    for c in all_cols:
        header += f"  {c:>16s}"
    header += f"  {'best':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key in sorted(bench_entries):
        _, M, _ = key
        times = bench_entries[key]
        totals = {c: times[c][0] + times[c][1] for c in times}
        best = min(totals, key=totals.get) if totals else "N/A"
        row = f"  {M:6d}"
        for c in all_cols:
            if c in times:
                g, f = times[c]
                row += f"  {g + f:8.1f}({g:4.1f}+{f:4.1f})"
            else:
                row += f"  {'N/A':>16s}"
        row += f"  {best:>8s}"
        print(row)


# ---------------------------------------------------------------------------
# Session-scoped fixture: print timing table at end (pytest only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def print_timing_stats():
    """Print collected GPU profiler timings at end of session."""
    yield

    if not timing_stats:
        return

    print("\n" + "=" * 90)
    print("GPU Kernel Timing (torch.profiler, microseconds)")
    print("=" * 90)

    # --- Per-backend correctness/perf tests (pre_mapping, post_mapping, hc_head) ---
    for test_type in ("pre_mapping", "post_mapping", "fused_hc", "hc_head"):
        entries = {
            k: v for k, v in timing_stats.items() if isinstance(k, tuple) and k[0] == test_type
        }
        if not entries:
            continue

        dim_label = "m" if test_type == "hc_head" else "n"
        print(f"\n{test_type.upper()}")

        all_backends = sorted({b for d in entries.values() for b in d})
        header = f"  {dim_label:>6s}  hidden"
        for b in all_backends:
            header += f"  {b:>10s}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for key in sorted(entries):
            _, dim_val, hidden = key
            row = f"  {dim_val:6d}  {hidden:6d}"
            for b in all_backends:
                us = entries[key].get(b)
                row += f"  {us:10.1f}" if us is not None else f"  {'N/A':>10s}"
            print(row)

    # --- Low-level pipeline bench table (only populated when run via main()) ---
    bench_entries = {
        k: v for k, v in timing_stats.items() if isinstance(k, tuple) and k[0] == "bench_pre"
    }
    _print_bench_timing_table(bench_entries)

    print("\n" + "=" * 90)


def main():
    """Run pre_mapping pipeline benchmark (GEMM + BigFuse) for various M.
    Invoked when running: python test_mhc.py
    """
    torch.manual_seed(42)
    bench_M = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    bench_stats = {}
    for M in bench_M:
        bench_stats[("bench_pre", M, HIDDEN_SIZE)] = run_bench_pre_mapping(M)

    print("\n" + "=" * 90)
    print("GPU Kernel Timing (torch.profiler, microseconds) — benchmark only")
    print("=" * 90)
    _print_bench_timing_table(bench_stats)
    print("\n" + "=" * 90)


if __name__ == "__main__":
    main()
