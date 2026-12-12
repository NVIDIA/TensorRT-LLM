# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Test cases for the CuTE DSL argmax kernel.

The kernel uses CuTE for N >= 256 (aligned to 32), otherwise falls back to torch.max.
Only float32 uses the CuTE kernel; float16/bfloat16 use torch.max fallback.
"""

import pytest
import torch
from utils.util import getSMVersion

from tensorrt_llm._torch.kernels.argmax import argmax

pytestmark = pytest.mark.skipif(
    getSMVersion() < 90,
    reason="the CuTe DSL argmax kernel is only supported on SM90+",
)

# Increase dynamo cache for parameterized tests
torch._dynamo.config.cache_size_limit = 1024
torch._dynamo.config.accumulated_cache_size_limit = 1024

# ============================================================================
# Constants for test configurations
# ============================================================================
# N values where CuTE kernel is used (N >= 256, aligned to 32)
LARGE_N_VALUES = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 201088, 262144]

# N values that use torch.max fallback (N < 256)
SMALL_N_VALUES = [8, 16, 32, 64, 128]

# Typical LLM vocab sizes for performance testing
VOCAB_SIZES = [32000, 32768, 65536, 128256, 131072, 201088, 262144]


# ============================================================================
# Correctness Tests
# ============================================================================
@pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize("N", LARGE_N_VALUES)
@pytest.mark.parametrize("M", [1, 4, 37, 199, 1024])
def test_argmax_large_n(M, N, input_dtype):
    """Test argmax with CuTE kernel (N >= 256, aligned)."""
    device = "cuda"
    atol, rtol = 1e-4, 1e-4

    torch.random.manual_seed(42)
    x = 0.1 * torch.randn(M, N, device=device, dtype=input_dtype)

    out = argmax(x)
    expected_max, expected_idx = torch.max(x, dim=-1, keepdim=True)

    assert out.shape == (M, 2)
    assert out.dtype == input_dtype

    torch.testing.assert_close(out[:, 0:1], expected_max, atol=atol, rtol=rtol)
    torch.testing.assert_close(out[:, 1:2].long(), expected_idx, atol=0, rtol=0)


@pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize("N", SMALL_N_VALUES)
def test_argmax_small_n(N, input_dtype):
    """Test argmax with torch.max fallback (N < 256)."""
    device = "cuda"
    M = 4

    for max_pos in [0, N // 4, N // 2, 3 * N // 4, N - 1]:
        x = torch.full((M, N), -100.0, dtype=input_dtype, device=device)
        x[:, max_pos] = 0.0

        out = argmax(x)

        for row in range(M):
            assert out[row, 0].item() == 0.0, f"Row {row}: max value should be 0.0"
            assert out[row, 1].item() == float(max_pos), f"Row {row}: argmax wrong"


@pytest.mark.parametrize("input_dtype", [torch.float32])
def test_argmax_mtp_case(input_dtype):
    """Test the specific MTP test case (N=8, max at index 1)."""
    x = torch.tensor(
        [[-100.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0]],
        dtype=input_dtype,
        device="cuda",
    )
    out = argmax(x)

    assert out.shape == (1, 2)
    assert out[0, 0].item() == 0.0, f"Expected max=0, got {out[0, 0].item()}"
    assert out[0, 1].item() == 1.0, f"Expected argmax=1, got {out[0, 1].item()}"


@pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize("N", [255, 256, 257, 1023, 1024, 1025, 32000, 32001])
def test_argmax_alignment_fallback(N, input_dtype):
    """Test aligned vs unaligned N values (unaligned falls back to torch.max)."""
    device = "cuda"
    M = 4

    torch.random.manual_seed(42)
    x = torch.randn(M, N, device=device, dtype=input_dtype)

    out = argmax(x)
    expected_max, expected_idx = torch.max(x, dim=-1, keepdim=True)

    torch.testing.assert_close(out[:, 0:1], expected_max, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out[:, 1:2].long(), expected_idx, atol=0, rtol=0)


# ============================================================================
# CUDA Graph Tests
# ============================================================================
@pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize("N", [1024, 32768, 131072])
@pytest.mark.parametrize("M", [1, 16, 256])
def test_argmax_cudagraphs(M, N, input_dtype):
    """Test that argmax is CUDA graph capturable."""
    device = "cuda"

    torch.random.manual_seed(0)
    x = 0.1 * torch.randn(M, N, device=device, dtype=input_dtype)

    # Warmup
    _ = argmax(x)
    torch.cuda.synchronize()

    # Capture graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = argmax(x)

    graph.replay()
    torch.cuda.synchronize()

    # Verify
    expected_max, expected_idx = torch.max(x, dim=-1, keepdim=True)
    torch.testing.assert_close(out[:, 0:1], expected_max, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out[:, 1:2].long(), expected_idx, atol=0, rtol=0)


# ============================================================================
# Performance Tests
# ============================================================================
@pytest.mark.parametrize("N", VOCAB_SIZES)
def test_argmax_performance(N):
    """Compare CuTE argmax vs torch.max performance."""
    device = "cuda"
    dtype = torch.float32
    num_iters = 100
    M_values = [4, 16, 64, 256, 1024]

    print(f"\n{'=' * 70}")
    print(f"N={N:>6} | {'M':>5} | {'CuTE':>10} | {'torch':>10} | {'Speedup':>8}")
    print(f"{'-' * 70}")

    for M in M_values:
        torch.random.manual_seed(0)
        x = 0.1 * torch.randn(M, N, device=device, dtype=dtype)

        # Warmup
        _ = argmax(x)
        _ = torch.max(x, dim=-1)
        torch.cuda.synchronize()

        # CuTE graph
        out = None
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            for _ in range(num_iters):
                out = argmax(x)

        # torch.max graph
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            for _ in range(num_iters):
                _, _ = torch.max(x, dim=-1)

        # Time CuTE
        torch.cuda.synchronize()
        t1 = torch.cuda.Event(enable_timing=True)
        t2 = torch.cuda.Event(enable_timing=True)
        t1.record()
        g1.replay()
        t2.record()
        torch.cuda.synchronize()
        cute_ms = t1.elapsed_time(t2) / num_iters

        # Time torch.max
        t1.record()
        g2.replay()
        t2.record()
        torch.cuda.synchronize()
        torch_ms = t1.elapsed_time(t2) / num_iters

        speedup = torch_ms / cute_ms if cute_ms > 0 else float("inf")
        status = "✓" if speedup > 1 else "✗"

        print(
            f"       | {M:>5} | {cute_ms:>8.4f}ms | {torch_ms:>8.4f}ms | {speedup:>5.2f}x {status}"
        )

    print(f"{'=' * 70}")

    # Verify correctness
    expected_max, expected_idx = torch.max(x, dim=-1, keepdim=True)
    torch.testing.assert_close(out[:, 0:1], expected_max, atol=1e-4, rtol=1e-4)


# ============================================================================
# Blackwell Persistent GEMM Exact Block-32/64 Gumbel-Max Epilogue Tests
# ============================================================================
def _make_mxfp8_unit_scales(m: int, n: int, k: int, device: torch.device):
    sf_m = (m + 127) // 128
    sf_n = (n + 127) // 128
    sf_k = ((k // 32) + 3) // 4
    sfa = torch.full((sf_m * sf_k * 512,), 127, dtype=torch.uint8, device=device)
    sfb = torch.full((sf_n * sf_k * 512,), 127, dtype=torch.uint8, device=device)
    return sfa, sfb, sf_m, sf_n, sf_k


@pytest.mark.skipif(
    getSMVersion() not in (100, 103),
    reason="Blackwell persistent GEMM argmax epilogue requires SM100/SM103",
)
def test_persistent_gemm_gumbel_greedy_and_boundaries():
    """Verify T<=1e-4 exact greedy parity, CUDA-graph replay, and numerical boundary guards."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import argmax_tokens_from_keys
    from tensorrt_llm._torch.kernels.blackwell.dense_blockscaled_gemm_persistent import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )
    from tensorrt_llm._torch.kernels.blackwell.dense_gemm_persistent import (
        PersistentDenseGemmKernel,
    )

    device = torch.device("cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def ptr(t: torch.Tensor, dtype, align: int):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    # 1. MXFP8 block-scaled persistent GEMM: T=0 greedy parity across ties, unaligned valid_n,
    #    non-64-aligned vocab_offset, argmax_mslots=0 multi-M-tile flush, and CUDA-graph replay.
    m, n, k = 300, 301, 256
    vocab_offset = 16160
    gen = torch.Generator(device=device).manual_seed(7)
    a_f = torch.randint(-2, 3, (m, k), device=device, generator=gen, dtype=torch.int32).float()
    b_f = torch.randint(-2, 3, (n, k), device=device, generator=gen, dtype=torch.int32).float()
    # Force columns 5, 17, and 299 to tie as the strict unique maximum on rows 0..3.
    a_f[:4] = 0.0
    a_f[:4, 0] = 2.0
    b_f[:, 0] = 0.0
    b_f[[5, 17, 299], 0] = 2.0
    a_fp8 = a_f.to(torch.float8_e4m3fn).contiguous()
    b_fp8 = b_f.to(torch.float8_e4m3fn).contiguous()
    sfa, sfb, sf_m, sf_n, sf_k = _make_mxfp8_unit_scales(m, n, k, device)
    alpha = torch.ones((1,), dtype=torch.float32, device=device)
    alpha_cute = cute.runtime.from_dlpack(alpha)

    keys = torch.zeros((m,), dtype=torch.int64, device=device)
    tokens = torch.empty((m,), dtype=torch.int64, device=device)
    temps = torch.zeros((m,), dtype=torch.float32, device=device)
    temps[1] = 1e-4  # greedy threshold boundary
    temps[2] = -1.0  # negative temperature -> greedy
    temps[3] = float("nan")  # NaN temperature -> greedy
    seeds = torch.full((m,), -1, dtype=torch.int64, device=device)
    offsets = torch.full((m,), (1 << 32) - 1, dtype=torch.int64, device=device)

    gemm_mxfp8 = Sm100BlockScaledPersistentDenseGemmKernel(
        32, (256, 128), (2, 1), argmax_gumbel=True, argmax_mslots=0
    )
    # max_active_clusters=1 forces the same cluster to process both M tiles (exercises rollover).
    clusters = 1
    ptrs_mxfp8 = (
        ptr(a_fp8, cutlass.Float8E4M3FN, 32),
        ptr(b_fp8, cutlass.Float8E4M3FN, 32),
        ptr(sfa, cutlass.Float8E8M0FNU, 16),
        ptr(sfb, cutlass.Float8E8M0FNU, 16),
        ptr(keys, cutlass.Int64, 16),
        ptr(temps, cutlass.Float32, 4),
        ptr(seeds, cutlass.Int64, 8),
        ptr(offsets, cutlass.Int64, 8),
    )
    compiled_mxfp8 = cute.compile(
        gemm_mxfp8.wrapper_argmax_gumbel,
        m,
        n,
        k,
        sf_m,
        sf_n,
        sf_k,
        vocab_offset,
        1,
        *ptrs_mxfp8,
        alpha_cute,
        clusters,
        stream,
        options="--opt-level 2",
    )
    expected = torch.argmax((a_f @ b_f.T).to(torch.bfloat16).float(), dim=-1) + vocab_offset
    assert torch.all(expected[:4] == vocab_offset + 5)
    compiled_mxfp8(m, n, k, sf_m, sf_n, sf_k, vocab_offset, *ptrs_mxfp8, alpha_cute, stream)
    argmax_tokens_from_keys(keys, tokens)
    assert torch.equal(tokens, expected)

    # CUDA-graph capture + replay with updated inputs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap_stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled_mxfp8(m, n, k, sf_m, sf_n, sf_k, vocab_offset, *ptrs_mxfp8, alpha_cute, cap_stream)
        argmax_tokens_from_keys(keys, tokens)
    for step in range(2):
        a_new = torch.randint(-2, 3, (m, k), device=device, generator=gen, dtype=torch.int32)
        a_fp8.copy_(a_new.float().to(torch.float8_e4m3fn))
        graph.replay()
        torch.cuda.synchronize()
        want = (
            torch.argmax((a_new.float() @ b_f.T).to(torch.bfloat16).float(), dim=-1) + vocab_offset
        )
        assert torch.equal(tokens, want), f"CUDA graph replay mismatch at step {step}"

    # 2. BF16 persistent GEMM: Gumbel numerical boundaries (-inf row, NaN, +inf logit, +inf T, Philox).
    bm, bn, bk = 128, 256, 128
    max_bf16 = torch.finfo(torch.bfloat16).max
    a_bf16 = torch.zeros((bm, bk), dtype=torch.bfloat16, device=device)
    b_bf16 = torch.zeros((bn, bk), dtype=torch.bfloat16, device=device)
    b_bf16[:, 0] = 1.0
    b_bf16[:, 1] = -1.0
    b_bf16[73, 1] = 0.0  # with a[1, 1]=+inf: (+inf)*0=NaN at col 73, (+inf)*(-1)=-inf elsewhere
    b_bf16[:, 2] = -1.0
    b_bf16[99, 2] = 1.0  # with a[3, 2]=+inf: +inf at col 99, -inf elsewhere (no NaN)
    # Columns 0..31 -> -max_bf16, 32..63 -> +max_bf16, 64.. -> -inf (overflow, no inf*0 NaN).
    b_bf16[:32, 3] = -max_bf16 / 2.0
    b_bf16[32:64, 3] = max_bf16 / 2.0
    b_bf16[64:, 4] = -max_bf16
    # Columns 0..31 -> 3 * 2**31 (exact BF16), 32.. -> -inf for single-block FMA-rounding check.
    b_bf16[:32, 5] = float(3 * (1 << 31))
    b_bf16[32:, 6] = -max_bf16
    # Row 2: largest finite BF16 at col 1 and 0 elsewhere at T=1 (max_z * LOG2_E overflows to +inf).
    b_bf16[1, 7] = max_bf16
    # Row 68: masked -inf cols 0..31 & 33..255, finite -max_bf16 at col 32 at T=1 (-inf scaling overflow).
    b_bf16[:, 8] = -max_bf16
    b_bf16[32, 8] = -max_bf16 / 2.0
    # Row 69: distinct negative-overflow blocks (-max_bf16 at col 0 vs -2.5e38 at col 32, rest -inf) at T=1.
    b_bf16[:, 9] = -max_bf16
    b_bf16[0, 9] = -max_bf16 / 2.0
    b_bf16[32, 9] = -1.25e38
    # Row 70: distinct positive-overflow blocks (+2.5e38 at col 0 vs +max_bf16 at col 32) at T=1.
    b_bf16[0, 10] = 2.5e38
    b_bf16[32, 10] = max_bf16
    # Rows 71..72: tied extreme maxima (max_bf16 at cols 0 and 1, 0 elsewhere) at T=1.441
    # (m_b ~= 3.3935e38 >= 3.39e38); fixed offsets 2/3 sample opposite sides of the 2-way CDF.
    b_bf16[0, 11] = max_bf16
    b_bf16[1, 11] = max_bf16
    a_bf16[:, 0] = 1.0
    a_bf16[0, 0] = float("-inf")  # row 0: all logits -inf -> must resolve to vocab_offset
    a_bf16[1, 0] = 0.0
    a_bf16[1, 1] = float("inf")  # row 1: NaN only at col 73 -> must pick 73 + vocab_offset
    a_bf16[2, 0] = 0.0
    a_bf16[2, 7] = 1.0  # row 2: max_bf16 at col 1, 0 elsewhere at T=1 -> must pick 1 + vocab_offset
    a_bf16[3, 0] = 0.0
    a_bf16[3, 2] = float(
        "inf"
    )  # row 3: +inf at col 99, -inf elsewhere -> must pick 99 + vocab_offset
    # Rows 4..67: opposite-maximum finite BF16 blocks at T=+inf with cols >= 64 at -inf.
    a_bf16[4:68, 0] = 0.0
    a_bf16[4:68, 3] = 2.0
    a_bf16[4:68, 4] = 2.0
    # Rows 68..70: extreme finite scaling-overflow ordering checks at T=1.0.
    a_bf16[68:71, 0] = 0.0
    a_bf16[68, 8] = 2.0
    a_bf16[69, 9] = 2.0
    a_bf16[70, 10] = 1.0
    # Rows 71..72: tied extreme maxima at T=1.441 (offset 2 -> u1~=0.131 -> col 0; offset 3 -> u1~=0.769 -> col 1).
    a_bf16[71:73, 0] = 0.0
    a_bf16[71:73, 11] = 1.0
    # Rows 73..127: 32 equal huge finite logits (3 * 2**31) at T=1.0 with cols >= 32 at -inf.
    a_bf16[73:128, 0] = 0.0
    a_bf16[73:128, 5] = 1.0
    a_bf16[73:128, 6] = 2.0

    keys_bf16 = torch.zeros((bm,), dtype=torch.int64, device=device)
    temps_bf16 = torch.ones((bm,), dtype=torch.float32, device=device)
    temps_bf16[4:68] = float("inf")
    temps_bf16[71:73] = 1.441
    seeds_bf16 = torch.full((bm,), -1, dtype=torch.int64, device=device)
    offsets_bf16 = torch.full((bm,), (1 << 32) - 1, dtype=torch.int64, device=device)
    offsets_bf16[4:68] = torch.arange(64, dtype=torch.int64, device=device) + ((1 << 32) - 32)
    offsets_bf16[71] = 2
    offsets_bf16[72] = 3
    offsets_bf16[73:128] = torch.arange(55, dtype=torch.int64, device=device) + 1000

    gemm_bf16 = PersistentDenseGemmKernel(
        cutlass.Float32, False, (128, 128), (1, 1), argmax_gumbel=True
    )
    clusters_1 = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    ptrs_bf16 = (
        ptr(a_bf16, cutlass.BFloat16, 16),
        ptr(b_bf16, cutlass.BFloat16, 16),
        ptr(keys_bf16, cutlass.Int64, 16),
        ptr(temps_bf16, cutlass.Float32, 4),
        ptr(seeds_bf16, cutlass.Int64, 8),
        ptr(offsets_bf16, cutlass.Int64, 8),
    )
    compiled_bf16 = cute.compile(
        gemm_bf16.wrapper_argmax_gumbel,
        bm,
        bn,
        bk,
        vocab_offset,
        *ptrs_bf16,
        clusters_1,
        stream,
        options="--opt-level 2",
    )
    compiled_bf16(bm, bn, bk, vocab_offset, *ptrs_bf16, stream)
    out_bf16 = argmax_tokens_from_keys(keys_bf16)
    assert out_bf16[0].item() == vocab_offset
    assert out_bf16[1].item() == vocab_offset + 73
    assert out_bf16[2].item() == vocab_offset + 1
    assert out_bf16[3].item() == vocab_offset + 99
    assert out_bf16[68].item() == vocab_offset + 32
    assert out_bf16[69].item() == vocab_offset + 32
    assert out_bf16[70].item() == vocab_offset + 32
    assert out_bf16[71].item() == vocab_offset + 0
    assert out_bf16[72].item() == vocab_offset + 1
    inf_local = out_bf16[4:68] - vocab_offset
    assert torch.all((inf_local >= 0) & (inf_local < 64))
    assert bool((inf_local < 32).any()) and bool((inf_local >= 32).any())
    huge_local = out_bf16[73:128] - vocab_offset
    assert torch.all((huge_local >= 0) & (huge_local < 32))
    assert len(set(huge_local.tolist())) > 4

    # 3. Output/workspace validation (invalid dtype, overlap, disjoint tail, 2D keys, OOM before
    #    launch) must not pollute shared key scratch, and two concurrent streams stay isolated.
    from unittest.mock import patch

    import tensorrt_llm._torch.kernels.blackwell.argmax_epilogue as ae_mod
    from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import bf16_head_argmax

    x_hi = torch.zeros((4, 128), dtype=torch.bfloat16, device=device)
    w_hi = torch.zeros((128, 128), dtype=torch.bfloat16, device=device)
    x_hi[:, 0] = 10.0
    w_hi[9, 0] = 10.0
    with pytest.raises(ValueError, match="tokens must be contiguous int64"):
        bf16_head_argmax(x_hi, w_hi, tokens=torch.empty((4,), dtype=torch.int32, device=device))
    alias_keys = torch.zeros((8,), dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="overlap"):
        bf16_head_argmax(x_hi, w_hi, tokens=alias_keys[:4], keys=alias_keys)
    # Alias rejection must happen before GEMM launch, leaving the active prefix untouched.
    assert torch.all(alias_keys[:4] == 0)
    # Disjoint tail of an oversized key buffer must remain valid.
    tail_tokens = bf16_head_argmax(x_hi, w_hi, tokens=alias_keys[4:8], keys=alias_keys)
    assert torch.all(tail_tokens == 9) and torch.all(alias_keys[:4] == 0)
    with pytest.raises(ValueError, match="1D contiguous int64"):
        bf16_head_argmax(x_hi, w_hi, keys=torch.zeros((1, 4), dtype=torch.int64, device=device))
    with patch("torch.empty", side_effect=torch.OutOfMemoryError("injected")):
        with pytest.raises(torch.OutOfMemoryError):
            bf16_head_argmax(x_hi, w_hi)
    x_lo = torch.zeros((4, 128), dtype=torch.bfloat16, device=device)
    w_lo = torch.zeros((128, 128), dtype=torch.bfloat16, device=device)
    x_lo[:, 0] = 1.0
    w_lo[3, 0] = 1.0
    valid_out = torch.empty((4,), dtype=torch.int64, device=device)
    bf16_head_argmax(x_lo, w_lo, tokens=valid_out)
    assert torch.all(valid_out == 3)

    # Two distinct streams + concurrently captured CUDA graphs use distinct default workspaces.
    seen_ptrs: list[int] = []
    orig_key_scratch = ae_mod._key_scratch

    def _spy_key_scratch(rows_arg, dev_arg):
        buf = orig_key_scratch(rows_arg, dev_arg)
        seen_ptrs.append(buf.data_ptr())
        return buf

    s_a, s_b = torch.cuda.Stream(), torch.cuda.Stream()
    out_a = torch.empty((4,), dtype=torch.int64, device=device)
    out_b = torch.empty((4,), dtype=torch.int64, device=device)
    ev_start = torch.cuda.Event()
    ev_start.record()
    with patch.object(ae_mod, "_key_scratch", side_effect=_spy_key_scratch):
        with torch.cuda.stream(s_a):
            s_a.wait_event(ev_start)
            bf16_head_argmax(x_hi, w_hi, tokens=out_a)
        with torch.cuda.stream(s_b):
            s_b.wait_event(ev_start)
            bf16_head_argmax(x_lo, w_lo, tokens=out_b)
    torch.cuda.synchronize()
    assert len(seen_ptrs) == 2 and seen_ptrs[0] != seen_ptrs[1]
    assert torch.all(out_a == 9) and torch.all(out_b == 3)

    # Same-stream lock-pinning regression: pause caller A after it acquires stream s_a's lock
    # (before _key_scratch), force cache eviction from another stream, then launch caller B on
    # s_a with a different winner. Deterministically verify slot retention AND that B reaches and
    # blocks on A's exact pinned lock before A is released, with zero sleep-based timing.
    import threading

    a_at_scratch = threading.Event()
    release_a = threading.Event()
    b_reached_lock = threading.Event()
    b_acquired_lock = threading.Event()
    b_done = threading.Event()
    s_evict = torch.cuda.Stream()
    out_race_a = torch.empty((4,), dtype=torch.int64, device=device)
    out_race_b = torch.empty((4,), dtype=torch.int64, device=device)
    out_evict = torch.empty((4,), dtype=torch.int64, device=device)
    a_tid = [0]
    b_tid = [0]
    b_seen_locks: list[object] = []
    race_errors: list[BaseException] = []

    class _TrackedLock:
        def __init__(self) -> None:
            self._inner = threading.Lock()

        def __enter__(self) -> "_TrackedLock":
            if threading.get_ident() == b_tid[0]:
                b_seen_locks.append(self)
                b_reached_lock.set()
            self._inner.acquire()
            if threading.get_ident() == b_tid[0]:
                b_acquired_lock.set()
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            self._inner.release()
            return False

    class _TrackedSlot(ae_mod._StreamKeySlot):
        def __init__(self) -> None:
            super().__init__()
            self.lock = _TrackedLock()  # type: ignore[assignment]

    def _pausing_key_scratch(rows_arg, dev_arg):
        if threading.get_ident() == a_tid[0] and not a_at_scratch.is_set():
            a_at_scratch.set()
            assert release_a.wait(timeout=10.0)
        return orig_key_scratch(rows_arg, dev_arg)

    def _run_a():
        try:
            a_tid[0] = threading.get_ident()
            with torch.cuda.stream(s_a):
                bf16_head_argmax(x_hi, w_hi, tokens=out_race_a)
        except BaseException as exc:  # pragma: no cover
            race_errors.append(exc)

    def _run_b():
        try:
            b_tid[0] = threading.get_ident()
            with torch.cuda.stream(s_a):
                bf16_head_argmax(x_lo, w_lo, tokens=out_race_b)
        except BaseException as exc:  # pragma: no cover
            race_errors.append(exc)
        finally:
            b_done.set()

    cache_key = (ae_mod._device_index(device), s_a.cuda_stream)
    with ae_mod._KEY_SCRATCH_META_LOCK:
        ae_mod._KEY_SCRATCH.pop(cache_key, None)
        ae_mod._KEY_SCRATCH_SLOTS.pop(cache_key, None)

    with (
        patch.object(ae_mod, "_StreamKeySlot", _TrackedSlot),
        patch.object(ae_mod, "_MAX_STREAM_SCRATCH_ENTRIES", 1),
        patch.object(ae_mod, "_key_scratch", side_effect=_pausing_key_scratch),
    ):
        t_a = threading.Thread(target=_run_a)
        t_a.start()
        assert a_at_scratch.wait(timeout=10.0)
        with ae_mod._KEY_SCRATCH_META_LOCK:
            slot_before = ae_mod._KEY_SCRATCH_SLOTS[cache_key]
            assert slot_before.active == 1
        with torch.cuda.stream(s_evict):
            bf16_head_argmax(x_lo, w_lo, tokens=out_evict)
        with ae_mod._KEY_SCRATCH_META_LOCK:
            assert ae_mod._KEY_SCRATCH_SLOTS.get(cache_key) is slot_before
        t_b = threading.Thread(target=_run_b)
        t_b.start()
        assert b_reached_lock.wait(timeout=10.0)
        # B selected A's pinned lock, incremented active to 2, and is blocked while A holds it.
        assert b_seen_locks == [slot_before.lock]
        assert not b_acquired_lock.is_set() and not b_done.is_set()
        with ae_mod._KEY_SCRATCH_META_LOCK:
            assert slot_before.active == 2
        release_a.set()
        t_a.join(timeout=10.0)
        t_b.join(timeout=10.0)
    assert not t_a.is_alive() and not t_b.is_alive() and not race_errors
    assert b_acquired_lock.is_set() and b_done.is_set() and slot_before.active == 0
    with ae_mod._KEY_SCRATCH_META_LOCK:
        ae_mod._KEY_SCRATCH.pop(cache_key, None)
        ae_mod._KEY_SCRATCH_SLOTS.pop(cache_key, None)
    torch.cuda.synchronize()
    assert torch.all(out_race_a == 9) and torch.all(out_race_b == 3) and torch.all(out_evict == 3)

    seen_ptrs.clear()
    g_a, g_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with patch.object(ae_mod, "_key_scratch", side_effect=_spy_key_scratch):
        with torch.cuda.stream(s_a):
            with torch.cuda.graph(g_a, stream=s_a):
                bf16_head_argmax(x_hi, w_hi, tokens=out_a)
        with torch.cuda.stream(s_b):
            with torch.cuda.graph(g_b, stream=s_b):
                bf16_head_argmax(x_lo, w_lo, tokens=out_b)
    assert len(seen_ptrs) == 2 and seen_ptrs[0] != seen_ptrs[1]
    with torch.cuda.stream(s_a):
        out_a.zero_()
        g_a.replay()
    with torch.cuda.stream(s_b):
        out_b.zero_()
        g_b.replay()
    torch.cuda.synchronize()
    assert torch.all(out_a == 9) and torch.all(out_b == 3)

    # 4. BF16 add-base with CTA N=128 over multiple N tiles per CTA (sBase tile-boundary barrier)
    #    with nonzero GEMM contribution shifting row 0's winner to a distinct N tile.
    ab_m, ab_n, ab_k = 128, 1024, 128
    x_ab = torch.zeros((ab_m, ab_k), dtype=torch.bfloat16, device=device)
    w_ab = torch.zeros((ab_n, ab_k), dtype=torch.bfloat16, device=device)
    base_ab = torch.full((ab_m, ab_n), -2.0, dtype=torch.bfloat16, device=device)
    base_only_cols = torch.tensor([(r * 137 + 19) % ab_n for r in range(ab_m)], device=device)
    base_ab[torch.arange(ab_m, device=device), base_only_cols] = 5.0
    # Row 0: base-only winner is col 19 (tile 0, base=5.0), GEMM-only winner is col 777
    # (tile 6, dot=16.0, base=-2.0 -> sum=14.0), combined winner is col 531 (tile 4, dot=12.0,
    # base=4.5 -> sum=16.5).
    x_ab[0, 0] = 4.0
    w_ab[531, 0] = 3.0
    w_ab[777, 0] = 4.0
    base_ab[0, 531] = 4.5
    gemm_bf16_ref = (x_ab @ w_ab.T).to(torch.bfloat16).float()
    want_cols = torch.argmax(base_ab.float() + gemm_bf16_ref, dim=-1)
    assert want_cols[0].item() == 531
    assert torch.argmax(base_ab[0].float()).item() == 19
    assert torch.argmax(gemm_bf16_ref[0]).item() == 777
    keys_ab = torch.zeros((ab_m,), dtype=torch.int64, device=device)
    gemm_ab = PersistentDenseGemmKernel(
        cutlass.Float32, False, (128, 128), (1, 1), argmax_add_base=True, argmax_mslots=0
    )
    ptrs_ab = (
        ptr(x_ab, cutlass.BFloat16, 16),
        ptr(w_ab, cutlass.BFloat16, 16),
        ptr(base_ab, cutlass.BFloat16, 2),
        ptr(keys_ab, cutlass.Int64, 8),
    )
    # max_active_clusters=1 forces a single CTA to iterate all 8 consecutive N-tiles.
    compiled_ab = cute.compile(
        gemm_ab.wrapper_argmax_base,
        ab_m,
        ab_n,
        ab_k,
        cutlass.Int64(base_ab.stride(0)),
        cutlass.Int32(0),
        *ptrs_ab,
        1,
        stream,
        options="--opt-level 2",
    )
    compiled_ab(
        ab_m, ab_n, ab_k, cutlass.Int64(base_ab.stride(0)), cutlass.Int32(0), *ptrs_ab, stream
    )
    assert torch.equal(argmax_tokens_from_keys(keys_ab), want_cols)

    # 5. Alpha-scaled NVFP4 (sf_vec_size=16) masks padded columns AFTER alpha (alpha <= 0).
    nv_m, nv_n, nv_k = 128, 33, 256
    a_nv = torch.zeros((nv_m, nv_k // 2), dtype=torch.uint8, device=device)
    b_nv = torch.zeros((nv_n, nv_k // 2), dtype=torch.uint8, device=device)
    # FP4 E2M1 nibble 0x2 == +1.0; set first two K elements to +1.0 on a and on cols 0..31 of b.
    a_nv[:, 0] = 0x22
    b_nv[:32, 0] = 0x22
    b_nv[32, 0] = 0x00  # col 32 has dot=0; with alpha=-1 cols 0..31 become -2 < 0 so col 32 wins
    sf_m_nv = (nv_m + 127) // 128
    sf_n_nv = (nv_n + 127) // 128
    sf_k_nv = ((nv_k // 16) + 3) // 4
    sfa_nv = torch.full((sf_m_nv * 128 * sf_k_nv * 4,), 0x38, dtype=torch.uint8, device=device)
    sfb_nv = torch.full((sf_n_nv * 128 * sf_k_nv * 4,), 0x38, dtype=torch.uint8, device=device)
    keys_nv = torch.zeros((nv_m,), dtype=torch.int64, device=device)
    alpha_nv = torch.tensor([-1.0], dtype=torch.float32, device=device)
    alpha_nv_cute = cute.runtime.from_dlpack(alpha_nv)
    gemm_nv = Sm100BlockScaledPersistentDenseGemmKernel(
        16, (128, 128), (1, 1), argmax_out=True, argmax_mslots=0
    )
    ptrs_nv = (
        ptr(a_nv, cutlass.Float4E2M1FN, 32),
        ptr(b_nv, cutlass.Float4E2M1FN, 32),
        ptr(sfa_nv, cutlass.Float8E4M3FN, 16),
        ptr(sfb_nv, cutlass.Float8E4M3FN, 16),
        ptr(keys_nv, cutlass.Int64, 8),
    )
    compiled_nv = cute.compile(
        gemm_nv.wrapper_argmax,
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int32(0),
        1,
        *ptrs_nv,
        alpha_nv_cute,
        clusters_1,
        stream,
        options="--opt-level 2",
    )
    compiled_nv(
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int32(0),
        *ptrs_nv,
        alpha_nv_cute,
        stream,
    )
    assert torch.all(argmax_tokens_from_keys(keys_nv) == 32)
    alpha_nv.fill_(0.0)
    compiled_nv(
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int32(0),
        *ptrs_nv,
        alpha_nv_cute,
        stream,
    )
    assert torch.all(argmax_tokens_from_keys(keys_nv) == 0)
    # NVFP4 add-base also applies alpha=-1 before adding base: cols 0..31 get -2+0=-2, col 32 gets 0+1=1.
    alpha_nv.fill_(-1.0)
    base_nv = torch.zeros((nv_m, nv_n), dtype=torch.bfloat16, device=device)
    base_nv[:, 32] = 1.0
    gemm_nv_ab = Sm100BlockScaledPersistentDenseGemmKernel(
        16, (128, 128), (1, 1), argmax_out=True, argmax_add_base=True, argmax_mslots=0
    )
    ptrs_nv_ab = (
        ptr(a_nv, cutlass.Float4E2M1FN, 32),
        ptr(b_nv, cutlass.Float4E2M1FN, 32),
        ptr(sfa_nv, cutlass.Float8E4M3FN, 16),
        ptr(sfb_nv, cutlass.Float8E4M3FN, 16),
        ptr(base_nv, cutlass.BFloat16, 2),
        ptr(keys_nv, cutlass.Int64, 8),
    )
    compiled_nv_ab = cute.compile(
        gemm_nv_ab.wrapper_argmax_base,
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int64(base_nv.stride(0)),
        cutlass.Int32(0),
        1,
        *ptrs_nv_ab,
        alpha_nv_cute,
        clusters_1,
        stream,
        options="--opt-level 2",
    )
    compiled_nv_ab(
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int64(base_nv.stride(0)),
        cutlass.Int32(0),
        *ptrs_nv_ab,
        alpha_nv_cute,
        stream,
    )
    assert torch.all(argmax_tokens_from_keys(keys_nv) == 32)
    # Non-BF16-exact alpha=1.003 rounds to bf16(1.0) in the ordinary NVFP4 epilogue:
    # col 0 gets 0 + 0 = 0, col 1 gets bf16(1.5) * bf16(1.003) + (-1.5) = 0 -> tie to col 0.
    a_nv_r = torch.zeros((nv_m, nv_k // 2), dtype=torch.uint8, device=device)
    b_nv_r = torch.zeros((nv_n, nv_k // 2), dtype=torch.uint8, device=device)
    a_nv_r[:, 0] = 0x02  # nibble 0 -> +1.0, nibble 1 -> 0.0
    b_nv_r[1, 0] = 0x03  # nibble 0 -> +1.5 (FP4 E2M1 0x3 == 1.5), col 0 -> 0.0
    base_nv_r = torch.zeros((nv_m, nv_n), dtype=torch.bfloat16, device=device)
    base_nv_r[:, 1] = -1.5
    alpha_nv.fill_(1.003)
    ptrs_nv_r = (
        ptr(a_nv_r, cutlass.Float4E2M1FN, 32),
        ptr(b_nv_r, cutlass.Float4E2M1FN, 32),
        ptr(sfa_nv, cutlass.Float8E4M3FN, 16),
        ptr(sfb_nv, cutlass.Float8E4M3FN, 16),
        ptr(base_nv_r, cutlass.BFloat16, 2),
        ptr(keys_nv, cutlass.Int64, 8),
    )
    compiled_nv_ab(
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int64(base_nv_r.stride(0)),
        cutlass.Int32(0),
        *ptrs_nv_r,
        alpha_nv_cute,
        stream,
    )
    assert torch.all(argmax_tokens_from_keys(keys_nv) == 0)
    # Companion NVFP4 case where base-only scoring would pick col 1, proving the GEMM term
    # contributes: col 0 gets bf16(1.5) * bf16(1.003) + (-1.5) = 0, col 1 gets 0 + 0 = 0 -> col 0.
    b_nv_r.zero_()
    b_nv_r[0, 0] = 0x03  # col 0 dot = +1.5, col 1 dot = 0.0
    base_nv_r.zero_()
    base_nv_r[:, 0] = -1.5  # base-only winner is col 1 (0.0 > -1.5)
    compiled_nv_ab(
        nv_m,
        nv_n,
        nv_k,
        sf_m_nv,
        sf_n_nv,
        sf_k_nv,
        cutlass.Int64(base_nv_r.stride(0)),
        cutlass.Int32(0),
        *ptrs_nv_r,
        alpha_nv_cute,
        stream,
    )
    assert torch.all(argmax_tokens_from_keys(keys_nv) == 0)

    # 6. Direct __call__ rejects q_fp8_tensor in argmax_out mode.
    gemm_reject = Sm100BlockScaledPersistentDenseGemmKernel(32, (128, 128), (1, 1), argmax_out=True)

    @cute.jit
    def _reject_q_fp8(a_p, b_p, sfa_p, sfb_p, k_p, alpha_t, cur_stream):
        a_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2)))
        b_t = cute.make_tensor(b_p, layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2)))
        sfa_t = cute.make_tensor(
            sfa_p,
            layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, 1), order=(2, 1, 4, 0, 3, 5)),
        )
        sfb_t = cute.make_tensor(
            sfb_p,
            layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, 1), order=(2, 1, 4, 0, 3, 5)),
        )
        c_t = cute.make_tensor(
            cute.recast_ptr(k_p, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)),
        )
        q_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)))
        am_t = cute.make_tensor(k_p, layout=cute.make_layout(m))
        gemm_reject(
            a_t,
            b_t,
            sfa_t,
            sfb_t,
            c_t,
            alpha_t,
            clusters_1,
            cur_stream,
            q_fp8_tensor=q_t,
            argmax_tensor=am_t,
        )

    with pytest.raises(ValueError, match="q_fp8_tensor"):
        cute.compile(
            _reject_q_fp8,
            ptr(a_fp8, cutlass.Float8E4M3FN, 32),
            ptr(b_fp8, cutlass.Float8E4M3FN, 32),
            ptr(sfa, cutlass.Float8E8M0FNU, 16),
            ptr(sfb, cutlass.Float8E8M0FNU, 16),
            ptr(keys, cutlass.Int64, 16),
            alpha_cute,
            stream,
        )

    @cute.jit
    def _reject_custom_epi_bs(a_p, b_p, sfa_p, sfb_p, k_p, alpha_t, cur_stream):
        a_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2)))
        b_t = cute.make_tensor(b_p, layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2)))
        sfa_t = cute.make_tensor(
            sfa_p,
            layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, 1), order=(2, 1, 4, 0, 3, 5)),
        )
        sfb_t = cute.make_tensor(
            sfb_p,
            layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, 1), order=(2, 1, 4, 0, 3, 5)),
        )
        c_t = cute.make_tensor(
            cute.recast_ptr(k_p, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)),
        )
        am_t = cute.make_tensor(k_p, layout=cute.make_layout(m))
        gemm_reject(
            a_t,
            b_t,
            sfa_t,
            sfb_t,
            c_t,
            alpha_t,
            clusters_1,
            cur_stream,
            epilogue_op=lambda x: -x,
            argmax_tensor=am_t,
        )

    with pytest.raises(ValueError, match="epilogue_op"):
        cute.compile(
            _reject_custom_epi_bs,
            ptr(a_fp8, cutlass.Float8E4M3FN, 32),
            ptr(b_fp8, cutlass.Float8E4M3FN, 32),
            ptr(sfa, cutlass.Float8E8M0FNU, 16),
            ptr(sfb, cutlass.Float8E8M0FNU, 16),
            ptr(keys, cutlass.Int64, 16),
            alpha_cute,
            stream,
        )

    gemm_dense_reject = PersistentDenseGemmKernel(
        cutlass.Float32, False, (128, 128), (1, 1), argmax_out=True
    )

    @cute.jit
    def _reject_custom_epi_dense(a_p, b_p, k_p, cur_stream):
        a_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((bm, bk, 1), order=(1, 0, 2)))
        b_t = cute.make_tensor(b_p, layout=cute.make_ordered_layout((bn, bk, 1), order=(1, 0, 2)))
        c_t = cute.make_tensor(
            cute.recast_ptr(k_p, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((bm, bn, 1), order=(1, 0, 2)),
        )
        am_t = cute.make_tensor(k_p, layout=cute.make_layout(bm))
        gemm_dense_reject(
            a_t,
            b_t,
            c_t,
            clusters_1,
            cur_stream,
            epilogue_op=lambda x: -x,
            argmax_tensor=am_t,
        )

    with pytest.raises(ValueError, match="epilogue_op"):
        cute.compile(
            _reject_custom_epi_dense,
            ptr(a_bf16, cutlass.BFloat16, 16),
            ptr(b_bf16, cutlass.BFloat16, 16),
            ptr(keys_bf16, cutlass.Int64, 16),
            stream,
        )

    @cute.jit
    def _reject_strided_keys_dense(a_p, b_p, k_p, cur_stream):
        a_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((bm, bk, 1), order=(1, 0, 2)))
        b_t = cute.make_tensor(b_p, layout=cute.make_ordered_layout((bn, bk, 1), order=(1, 0, 2)))
        c_t = cute.make_tensor(
            cute.recast_ptr(k_p, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((bm, bn, 1), order=(1, 0, 2)),
        )
        am_t = cute.make_tensor(k_p, layout=cute.make_layout((bm,), stride=(2,)))
        gemm_dense_reject(a_t, b_t, c_t, clusters_1, cur_stream, argmax_tensor=am_t)

    with pytest.raises(ValueError, match="1D contiguous Int64"):
        cute.compile(
            _reject_strided_keys_dense,
            ptr(a_bf16, cutlass.BFloat16, 16),
            ptr(b_bf16, cutlass.BFloat16, 16),
            ptr(keys_bf16, cutlass.Int64, 16),
            stream,
        )

    @cute.jit
    def _reject_short_keys_dense(a_p, b_p, k_p, cur_stream):
        a_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((bm, bk, 1), order=(1, 0, 2)))
        b_t = cute.make_tensor(b_p, layout=cute.make_ordered_layout((bn, bk, 1), order=(1, 0, 2)))
        c_t = cute.make_tensor(
            cute.recast_ptr(k_p, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((bm, bn, 1), order=(1, 0, 2)),
        )
        am_t = cute.make_tensor(k_p, layout=cute.make_layout(2))
        gemm_dense_reject(a_t, b_t, c_t, clusters_1, cur_stream, argmax_tensor=am_t)

    with pytest.raises(ValueError, match="argmax_tensor length"):
        cute.compile(
            _reject_short_keys_dense,
            ptr(a_bf16, cutlass.BFloat16, 16),
            ptr(b_bf16, cutlass.BFloat16, 16),
            ptr(keys_bf16, cutlass.Int64, 16),
            stream,
        )

    @cute.jit
    def _reject_dyn_batch_bs(
        a_p, b_p, sfa_p, sfb_p, k_p, alpha_t, dyn_l: cutlass.Int32, cur_stream
    ):
        a_t = cute.make_tensor(a_p, layout=cute.make_ordered_layout((m, k, dyn_l), order=(1, 0, 2)))
        b_t = cute.make_tensor(b_p, layout=cute.make_ordered_layout((n, k, dyn_l), order=(1, 0, 2)))
        sfa_t = cute.make_tensor(
            sfa_p,
            layout=cute.make_ordered_layout(
                (32, 4, sf_m, 4, sf_k, dyn_l), order=(2, 1, 4, 0, 3, 5)
            ),
        )
        sfb_t = cute.make_tensor(
            sfb_p,
            layout=cute.make_ordered_layout(
                (32, 4, sf_n, 4, sf_k, dyn_l), order=(2, 1, 4, 0, 3, 5)
            ),
        )
        c_t = cute.make_tensor(
            cute.recast_ptr(k_p, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, dyn_l), order=(1, 0, 2)),
        )
        am_t = cute.make_tensor(k_p, layout=cute.make_layout(m))
        gemm_reject(
            a_t, b_t, sfa_t, sfb_t, c_t, alpha_t, clusters_1, cur_stream, argmax_tensor=am_t
        )

    with pytest.raises(ValueError, match="static batch dimension L == 1"):
        cute.compile(
            _reject_dyn_batch_bs,
            ptr(a_fp8, cutlass.Float8E4M3FN, 32),
            ptr(b_fp8, cutlass.Float8E4M3FN, 32),
            ptr(sfa, cutlass.Float8E8M0FNU, 16),
            ptr(sfb, cutlass.Float8E8M0FNU, 16),
            ptr(keys, cutlass.Int64, 16),
            alpha_cute,
            cutlass.Int32(2),
            stream,
        )


@pytest.mark.skipif(
    getSMVersion() not in (100, 103),
    reason="Blackwell persistent GEMM argmax epilogue requires SM100/SM103",
)
def test_blockscaled_gemm_gumbel_unbiased_sampling():
    """Verify Block-64 Gumbel-Max epilogue is statistically unbiased, OOB-safe, and slot-invariant."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import argmax_tokens_from_keys
    from tensorrt_llm._torch.kernels.blackwell.dense_blockscaled_gemm_persistent import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    device = torch.device("cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def ptr(t: torch.Tensor, dtype, align: int):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    # Exact MXFP8 logits across 4 Block-64 subtiles with unaligned valid_n=200 and vocab_offset=16160.
    m, valid_n, k = 4096, 200, 128
    vocab_offset = 16160
    base_logits = torch.zeros((valid_n,), dtype=torch.float32, device=device)
    # 32 active tokens spread across all 4 blocks with non-trivial softmax probabilities.
    active_cols = torch.linspace(0, valid_n - 1, 32, device=device).long()
    base_logits.fill_(-8.0)
    base_logits[active_cols] = torch.linspace(0.0, 2.5, 32, device=device)
    # Give the 6 rare lanes inside the partial final Block-64 tile (cols 193..198, excluding
    # high-weight cols 192 & 199) exact FP8 logits (-2.5 = 4 * -0.625) so each stays below the
    # per-token cutoff (< 20) while their combined expected count (~60) catches dropped tail lanes.
    base_logits[193:199] = -2.5

    # Encode exact logits via rank-1 dot product: a[:, 0..3] = 1.0, b[j, 0..3] = logit[j] / 4.
    a_fp8 = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device=device)
    b_fp8 = torch.zeros((valid_n, k), dtype=torch.float8_e4m3fn, device=device)
    a_fp8[:, :4] = torch.ones((m, 4), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    b_fp8[:, :4] = (base_logits[:, None] / 4.0).expand(valid_n, 4).to(torch.float8_e4m3fn)
    exact_bf16_logits = (a_fp8[0:1].float() @ b_fp8.float().T).to(torch.bfloat16).float().squeeze(0)

    sfa, sfb, sf_m, sf_n, sf_k = _make_mxfp8_unit_scales(m, valid_n, k, device)
    alpha = torch.ones((1,), dtype=torch.float32, device=device)
    alpha_cute = cute.runtime.from_dlpack(alpha)

    keys = torch.zeros((m,), dtype=torch.int64, device=device)
    temps = torch.ones((m,), dtype=torch.float32, device=device)
    seeds = torch.full((m,), 20260101, dtype=torch.int64, device=device)
    offsets = torch.arange(m, dtype=torch.int64, device=device)
    # Force rows 0 and 137 to share identical (seed, offset) to check batch-slot invariance.
    offsets[137] = offsets[0]

    gemm = Sm100BlockScaledPersistentDenseGemmKernel(
        32,
        (256, 128),
        (2, 1),
        argmax_gumbel=True,
        wide_argmax_epi=True,
        b_evict_first=True,
    )
    clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
    ptrs = (
        ptr(a_fp8, cutlass.Float8E4M3FN, 32),
        ptr(b_fp8, cutlass.Float8E4M3FN, 32),
        ptr(sfa, cutlass.Float8E8M0FNU, 16),
        ptr(sfb, cutlass.Float8E8M0FNU, 16),
        ptr(keys, cutlass.Int64, 16),
        ptr(temps, cutlass.Float32, 4),
        ptr(seeds, cutlass.Int64, 8),
        ptr(offsets, cutlass.Int64, 8),
    )
    compiled = cute.compile(
        gemm.wrapper_argmax_gumbel,
        m,
        valid_n,
        k,
        sf_m,
        sf_n,
        sf_k,
        vocab_offset,
        1,
        *ptrs,
        alpha_cute,
        clusters,
        stream,
        options="--opt-level 2",
    )

    counts = torch.zeros((valid_n,), dtype=torch.float64, device=device)
    total_samples = 0
    for rep in range(4):
        offsets.copy_(torch.arange(rep * m, (rep + 1) * m, dtype=torch.int64, device=device))
        if rep == 0:
            offsets[137] = offsets[0]
        compiled(m, valid_n, k, sf_m, sf_n, sf_k, vocab_offset, *ptrs, alpha_cute, stream)
        drawn = argmax_tokens_from_keys(keys)
        assert bool(((drawn >= vocab_offset) & (drawn < vocab_offset + valid_n)).all())
        if rep == 0:
            assert drawn[0].item() == drawn[137].item()
            drawn = torch.cat([drawn[:137], drawn[138:]])
        counts.scatter_add_(0, drawn - vocab_offset, torch.ones_like(drawn, dtype=torch.float64))
        total_samples += drawn.numel()

    probs = torch.softmax(exact_bf16_logits.double(), dim=0)
    expected = probs * total_samples
    mask = expected >= 20.0
    dof = int(mask.sum().item()) - 1
    assert dof >= 15
    chi2_per_dof = (
        float((((counts[mask] - expected[mask]) ** 2) / expected[mask]).sum().item()) / dof
    )
    assert chi2_per_dof < 2.2, f"Gumbel-Max sampling biased: chi2/dof={chi2_per_dof:.3f}"
    # Pool only the 6 rare tail lanes (cols 193..198, excluding high-weight cols 192 & 199).
    rare_tail_mask = torch.zeros_like(mask)
    rare_tail_mask[193:199] = True
    assert not bool(mask[rare_tail_mask].any())
    tail_exp = float(expected[rare_tail_mask].sum().item())
    tail_obs = float(counts[rare_tail_mask].sum().item())
    assert tail_exp >= 40.0 and abs(tail_obs - tail_exp) <= 5.0 * (tail_exp**0.5)


@pytest.mark.skipif(
    getSMVersion() not in (100, 103),
    reason="Blackwell fused head launchers require SM100/SM103",
)
@pytest.mark.parametrize("backend", ["bf16", "mxfp8_b64", "mxfp8_b32"])
@pytest.mark.parametrize("temperature", [0.5, 1.0])
def test_fused_head_launchers_gumbel_unbiased_and_multi_bucket(backend, temperature):
    """Cover bf16_head_gumbel (Block-32) and mxfp8_head_gumbel (Block-64 and Block-32) unbiasedness
    at T in {0.5, 1.0}, plus exact greedy launchers across 1-CTA / 2-CTA / mslots>0 buckets."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CuTe DSL unavailable")
    from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
        _select_mxfp8_spec,
        bf16_head_argmax,
        bf16_head_gumbel,
        mxfp8_head_argmax,
        mxfp8_head_gumbel,
    )

    device = torch.device("cuda")
    # valid_n=224 (224 % 64 == 32 != 0) forces MXFP8 Block-32 (wide64=False); 192 picks Block-64.
    valid_n = 224 if backend == "mxfp8_b32" else 192
    if backend == "mxfp8_b32":
        assert _select_mxfp8_spec(4096, valid_n, gumbel=True)[3] is False
    elif backend == "mxfp8_b64":
        assert _select_mxfp8_spec(4096, valid_n, gumbel=True)[3] is True
    m, k = 4096, 128
    vocab_offset = 16160
    base_logits = torch.full((valid_n,), -8.0, dtype=torch.float32, device=device)
    active_cols = torch.linspace(0, valid_n - 1, 24, device=device).long()
    base_logits[active_cols] = torch.linspace(0.0, 2.0, 24, device=device)

    temps = torch.full((m,), temperature, dtype=torch.float32, device=device)
    seeds = torch.full((m,), 20260401, dtype=torch.int64, device=device)
    offsets = torch.arange(m, dtype=torch.int64, device=device)
    counts = torch.zeros((valid_n,), dtype=torch.float64, device=device)
    total_samples = 0

    if backend == "bf16":
        x_b = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
        w_b = torch.zeros((valid_n, k), dtype=torch.bfloat16, device=device)
        x_b[:, 0] = 1.0
        w_b[:, 0] = base_logits.to(torch.bfloat16)
        exact_logits = w_b[:, 0].float()
        for rep in range(4):
            offsets.copy_(torch.arange(rep * m, (rep + 1) * m, dtype=torch.int64, device=device))
            drawn = bf16_head_gumbel(
                x_b, w_b, temps, seeds, offsets, valid_n=valid_n, vocab_offset=vocab_offset
            )
            assert bool(((drawn >= vocab_offset) & (drawn < vocab_offset + valid_n)).all())
            counts.scatter_add_(
                0, drawn - vocab_offset, torch.ones_like(drawn, dtype=torch.float64)
            )
            total_samples += drawn.numel()
    else:
        a_fp8 = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device=device)
        b_fp8 = torch.zeros((valid_n, k), dtype=torch.float8_e4m3fn, device=device)
        a_fp8[:, :4] = torch.ones((m, 4), dtype=torch.float32, device=device).to(
            torch.float8_e4m3fn
        )
        b_fp8[:, :4] = (base_logits[:, None] / 4.0).expand(valid_n, 4).to(torch.float8_e4m3fn)
        exact_logits = (a_fp8[0:1].float() @ b_fp8.float().T).to(torch.bfloat16).float().squeeze(0)
        sfa, sfb, _, _, _ = _make_mxfp8_unit_scales(m, valid_n, k, device)
        for rep in range(4):
            offsets.copy_(torch.arange(rep * m, (rep + 1) * m, dtype=torch.int64, device=device))
            drawn = mxfp8_head_gumbel(
                a_fp8,
                sfa,
                b_fp8,
                sfb,
                temps,
                seeds,
                offsets,
                valid_n=valid_n,
                vocab_offset=vocab_offset,
            )
            assert bool(((drawn >= vocab_offset) & (drawn < vocab_offset + valid_n)).all())
            counts.scatter_add_(
                0, drawn - vocab_offset, torch.ones_like(drawn, dtype=torch.float64)
            )
            total_samples += drawn.numel()

    probs = torch.softmax(exact_logits.double() / temperature, dim=0)
    expected = probs * total_samples
    mask = expected >= 20.0
    dof = int(mask.sum().item()) - 1
    assert dof >= 10
    chi2_per_dof = (
        float((((counts[mask] - expected[mask]) ** 2) / expected[mask]).sum().item()) / dof
    )
    assert chi2_per_dof < 2.4, f"{backend} T={temperature} biased: chi2/dof={chi2_per_dof:.3f}"

    # Exercise 1-CTA (24), 2-CTA mslots=0 (200), and 2-CTA mslots>0 (520) greedy launcher buckets.
    if temperature == 1.0 and backend in ("bf16", "mxfp8_b64"):
        n_b = 512
        for rows_b in (24, 200, 520):
            row_groups = torch.arange(rows_b, device=device) % 16
            want = row_groups * 31 + 7
            if backend == "bf16":
                xb = torch.zeros((rows_b, k), dtype=torch.bfloat16, device=device)
                wb = torch.zeros((n_b, k), dtype=torch.bfloat16, device=device)
                for g_idx in range(16):
                    wb[g_idx * 31 + 7, g_idx] = 4.0
                xb[torch.arange(rows_b, device=device), row_groups] = 2.0
                got = bf16_head_argmax(xb, wb, valid_n=n_b)
            else:
                ab = torch.zeros((rows_b, k), dtype=torch.float8_e4m3fn, device=device)
                bb = torch.zeros((n_b, k), dtype=torch.float8_e4m3fn, device=device)
                for g_idx in range(16):
                    bb[g_idx * 31 + 7, g_idx] = torch.tensor(4.0, device=device).to(
                        torch.float8_e4m3fn
                    )
                ab[torch.arange(rows_b, device=device), row_groups] = torch.tensor(
                    2.0, device=device
                ).to(torch.float8_e4m3fn)
                sfa_b, sfb_b, _, _, _ = _make_mxfp8_unit_scales(rows_b, n_b, k, device)
                got = mxfp8_head_argmax(ab, sfa_b, bb, sfb_b, valid_n=n_b)
            assert torch.equal(got, want)


def _philox4x32_10_ref(c0: int, c1: int, c2: int, k0: int, k1: int) -> tuple[int, int]:
    """Exact Python reference matching `_philox4x32_10_pair` in `argmax_epilogue.py`."""
    m32 = 0xFFFFFFFF
    pc0, pc1, pc2, pc3 = c0 & m32, c1 & m32, c2 & m32, 0
    pk0, pk1 = k0 & m32, k1 & m32
    for r in range(10):
        p0 = 0xD2511F53 * pc0
        p1 = 0xCD9E8D57 * pc2
        ph0, pl0 = (p0 >> 32) & m32, p0 & m32
        ph1, pl1 = (p1 >> 32) & m32, p1 & m32
        pc0, pc1, pc2, pc3 = (ph1 ^ pc1 ^ pk0) & m32, pl1, (ph0 ^ pc3 ^ pk1) & m32, pl0
        if r < 9:
            pk0 = (pk0 + 0x9E3779B9) & m32
            pk1 = (pk1 + 0xBB67AE85) & m32
    return pc0, pc1


@pytest.mark.skipif(
    getSMVersion() not in (100, 103),
    reason="Blackwell fused head launchers require SM100/SM103",
)
def test_gumbel_deterministic_reference_bucket_and_shard_invariance():
    """Pin deterministic Block-32/64 Gumbel-Max properties that chi-square alone cannot catch:
    (1) token-for-token agreement with an FP64 Philox4x32-10 host reference on clear-margin rows
        for BF16 Block-32, MXFP8 Block-32, and MXFP8 Block-64;
    (2) exact bucket invariance across 1-CTA (24), 2-CTA mslots=0 (200), and 2-CTA mslots>0 (520)
        on a 129,280-column vocabulary (many-CTA Gumbel reduction);
    (3) exact shard invariance when combining `*_gumbel_keys` over disjoint shards into one buffer.
    """
    import math

    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("CuTe DSL unavailable")
    from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
        LOG2_E,
        argmax_tokens_from_keys,
        bf16_head_gumbel,
        bf16_head_gumbel_keys,
        mxfp8_head_gumbel,
        mxfp8_head_gumbel_keys,
    )

    device = torch.device("cuda")
    k = 128

    def _fp64_reference(
        logits_row: list[float],
        block_w: int,
        vocab_offset: int,
        temperature: float,
        seeds_list: list[int],
        offsets_list: list[int],
    ) -> list[int | None]:
        n_cols = len(logits_row)
        inv_t_log2 = LOG2_E / temperature
        expected: list[int | None] = []
        for seed, off in zip(seeds_list, offsets_list):
            s_lo, s_hi = seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
            o_lo, o_hi = off & 0xFFFFFFFF, (off >> 32) & 0xFFFFFFFF
            scored: list[tuple[float, int, int, int]] = []
            for b0 in range(0, n_cols, block_w):
                b1 = min(b0 + block_w, n_cols)
                r0, r1 = _philox4x32_10_ref(b0 + vocab_offset, o_lo, o_hi, s_lo, s_hi)
                u0 = (r0 + 0.5) * (2.0**-32)
                g_b = -math.log2(-math.log2(1.0 - u0))
                blk_vals = logits_row[b0:b1]
                max_z = max(blk_vals)
                m_b = max_z * inv_t_log2
                ws = [2.0 ** (z * inv_t_log2 - m_b) for z in blk_vals]
                s_b = m_b + math.log2(sum(ws)) + g_b
                scored.append((s_b, b0, b1, r1))
            scored.sort(key=lambda item: item[0], reverse=True)
            if len(scored) >= 2 and (scored[0][0] - scored[1][0]) < 0.05:
                expected.append(None)
                continue
            _, b0, b1, r1 = scored[0]
            blk_vals = logits_row[b0:b1]
            max_z = max(blk_vals)
            m_b = max_z * inv_t_log2
            ws = [2.0 ** (z * inv_t_log2 - m_b) for z in blk_vals]
            z_sum = sum(ws)
            target = min((r1 + 0.5) * (2.0**-32), 1.0 - 2.0**-24) * z_sum
            cum = 0.0
            picked = b1 - 1
            ambiguous = False
            for j, w in enumerate(ws):
                cum += w
                if abs(cum - target) < 1e-4 * z_sum:
                    ambiguous = True
                    break
                if cum > target:
                    picked = b0 + j
                    break
            expected.append(None if ambiguous else vocab_offset + picked)
        return expected

    # 1. Token-for-token check against FP64 Philox reference (BF16 B32, MXFP8 B32, MXFP8 B64).
    m_ref = 128
    vocab_off = 16160
    temp_val = 0.75
    temps = torch.full((m_ref,), temp_val, dtype=torch.float32, device=device)
    seeds = torch.full((m_ref,), 0x123456789ABCDEF, dtype=torch.int64, device=device)
    offsets = torch.arange(m_ref, dtype=torch.int64, device=device) + ((1 << 32) - 40)
    seeds_list = seeds.tolist()
    offsets_list = offsets.tolist()

    for mode, valid_n, block_w in [
        ("bf16", 224, 32),
        ("mxfp8_b32", 224, 32),
        ("mxfp8_b64", 192, 64),
    ]:
        base_logits = torch.full((valid_n,), -6.0, dtype=torch.float32, device=device)
        for idx in range(0, valid_n, 11):
            base_logits[idx] = -1.5 + 0.2 * (idx % 13)
        if mode == "bf16":
            x_b = torch.zeros((m_ref, k), dtype=torch.bfloat16, device=device)
            w_b = torch.zeros((valid_n, k), dtype=torch.bfloat16, device=device)
            x_b[:, 0] = 1.0
            w_b[:, 0] = base_logits.to(torch.bfloat16)
            exact_row = w_b[:, 0].float().tolist()
            got = bf16_head_gumbel(
                x_b, w_b, temps, seeds, offsets, valid_n=valid_n, vocab_offset=vocab_off
            ).tolist()
        else:
            a_fp8 = torch.zeros((m_ref, k), dtype=torch.float8_e4m3fn, device=device)
            b_fp8 = torch.zeros((valid_n, k), dtype=torch.float8_e4m3fn, device=device)
            a_fp8[:, :4] = torch.ones((m_ref, 4), dtype=torch.float32, device=device).to(
                torch.float8_e4m3fn
            )
            b_fp8[:, :4] = (base_logits[:, None] / 4.0).expand(valid_n, 4).to(torch.float8_e4m3fn)
            exact_row = (
                (a_fp8[0:1].float() @ b_fp8.float().T)
                .to(torch.bfloat16)
                .float()
                .squeeze(0)
                .tolist()
            )
            sfa, sfb, _, _, _ = _make_mxfp8_unit_scales(m_ref, valid_n, k, device)
            got = mxfp8_head_gumbel(
                a_fp8,
                sfa,
                b_fp8,
                sfb,
                temps,
                seeds,
                offsets,
                valid_n=valid_n,
                vocab_offset=vocab_off,
            ).tolist()
        ref = _fp64_reference(exact_row, block_w, vocab_off, temp_val, seeds_list, offsets_list)
        checked = [(g, r) for g, r in zip(got, ref) if r is not None]
        assert len(checked) >= int(0.8 * m_ref)
        mismatches = [(g, r) for g, r in checked if g != r]
        assert not mismatches, f"{mode} mismatches against FP64 Philox ref: {mismatches[:5]}"

    # 2. Bucket invariance across 1-CTA (24), 2-CTA mslots=0 (200), 2-CTA mslots>0 (520) at N=129280.
    n_large = 129280
    w_bf16_lg = torch.zeros((n_large, k), dtype=torch.bfloat16, device=device)
    hot_cols = torch.arange(7, n_large, 4096, device=device)
    for idx, col in enumerate(hot_cols.tolist()):
        w_bf16_lg[col, idx % 16] = 2.0 + 0.25 * (idx % 5)
    x_bf16_520 = torch.zeros((520, k), dtype=torch.bfloat16, device=device)
    for r in range(520):
        x_bf16_520[r, r % 16] = 1.0
        x_bf16_520[r, (r + 3) % 16] = 0.5
    temps_520 = torch.full((520,), 1.0, dtype=torch.float32, device=device)
    seeds_520 = torch.full((520,), 99887766, dtype=torch.int64, device=device)
    offsets_520 = torch.arange(520, dtype=torch.int64, device=device) + 500

    bf_24 = bf16_head_gumbel(
        x_bf16_520[:24], w_bf16_lg, temps_520[:24], seeds_520[:24], offsets_520[:24]
    )
    bf_200 = bf16_head_gumbel(
        x_bf16_520[:200], w_bf16_lg, temps_520[:200], seeds_520[:200], offsets_520[:200]
    )
    bf_520 = bf16_head_gumbel(x_bf16_520, w_bf16_lg, temps_520, seeds_520, offsets_520)
    assert torch.equal(bf_24, bf_200[:24]) and torch.equal(bf_200, bf_520[:200])

    a_fp8_520 = x_bf16_520.to(torch.float8_e4m3fn)
    b_fp8_lg = w_bf16_lg.to(torch.float8_e4m3fn)
    _, sfb_lg, _, _, _ = _make_mxfp8_unit_scales(520, n_large, k, device)
    sfa_24, _, _, _, _ = _make_mxfp8_unit_scales(24, n_large, k, device)
    sfa_200, _, _, _, _ = _make_mxfp8_unit_scales(200, n_large, k, device)
    sfa_520, _, _, _, _ = _make_mxfp8_unit_scales(520, n_large, k, device)
    fp8_24 = mxfp8_head_gumbel(
        a_fp8_520[:24], sfa_24, b_fp8_lg, sfb_lg, temps_520[:24], seeds_520[:24], offsets_520[:24]
    )
    fp8_200 = mxfp8_head_gumbel(
        a_fp8_520[:200],
        sfa_200,
        b_fp8_lg,
        sfb_lg,
        temps_520[:200],
        seeds_520[:200],
        offsets_520[:200],
    )
    fp8_520 = mxfp8_head_gumbel(
        a_fp8_520, sfa_520, b_fp8_lg, sfb_lg, temps_520, seeds_520, offsets_520
    )
    assert torch.equal(fp8_24, fp8_200[:24]) and torch.equal(fp8_200, fp8_520[:200])

    # 3. Shard invariance: splitting weights across shards into one key buffer matches full launch.
    m_sh = 64
    temps_sh = torch.full((m_sh,), 0.9, dtype=torch.float32, device=device)
    seeds_sh = torch.full((m_sh,), 77665544, dtype=torch.int64, device=device)
    offsets_sh = torch.arange(m_sh, dtype=torch.int64, device=device) + 321

    # BF16 Block-32 (256 = 128 + 128)
    x_sh = torch.randn((m_sh, k), dtype=torch.bfloat16, device=device) * 0.25
    w_sh_256 = torch.randn((256, k), dtype=torch.bfloat16, device=device) * 0.25
    full_bf16 = bf16_head_gumbel(x_sh, w_sh_256, temps_sh, seeds_sh, offsets_sh)
    keys_sh = torch.zeros((m_sh,), dtype=torch.int64, device=device)
    bf16_head_gumbel_keys(
        x_sh, w_sh_256[:128].contiguous(), temps_sh, seeds_sh, offsets_sh, keys_sh, vocab_offset=0
    )
    bf16_head_gumbel_keys(
        x_sh, w_sh_256[128:].contiguous(), temps_sh, seeds_sh, offsets_sh, keys_sh, vocab_offset=128
    )
    assert torch.equal(argmax_tokens_from_keys(keys_sh), full_bf16)

    # MXFP8 Block-64 (256 = 128 + 128) and Block-32 (288 = 96 + 96 + 96, all % 64 == 32)
    a_sh_fp8 = x_sh.to(torch.float8_e4m3fn)
    for total_n, shard_n in [(256, 128), (288, 96)]:
        b_sh_fp8 = (torch.randn((total_n, k), dtype=torch.bfloat16, device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        sfa_sh, sfb_full, _, _, _ = _make_mxfp8_unit_scales(m_sh, total_n, k, device)
        _, sfb_part, _, _, _ = _make_mxfp8_unit_scales(m_sh, shard_n, k, device)
        full_fp8 = mxfp8_head_gumbel(
            a_sh_fp8, sfa_sh, b_sh_fp8, sfb_full, temps_sh, seeds_sh, offsets_sh
        )
        for off_n in range(0, total_n, shard_n):
            mxfp8_head_gumbel_keys(
                a_sh_fp8,
                sfa_sh,
                b_sh_fp8[off_n : off_n + shard_n].contiguous(),
                sfb_part,
                temps_sh,
                seeds_sh,
                offsets_sh,
                keys_sh,
                vocab_offset=off_n,
            )
        assert torch.equal(argmax_tokens_from_keys(keys_sh), full_fp8)


# ============================================================================
# Manual Test Runner
# ============================================================================
if __name__ == "__main__":
    print("Running argmax tests...\n")

    print("1. MTP case (N=8)...")
    test_argmax_mtp_case(torch.float32)
    print("   ✓ Passed\n")

    print("2. Small N (torch.max fallback)...")
    for N in SMALL_N_VALUES:
        test_argmax_small_n(N, torch.float32)
    print("   ✓ Passed\n")

    print("3. Large N (CuTE kernel)...")
    for N in [256, 1024, 32768, 131072]:
        test_argmax_large_n(4, N, torch.float32)
    print("   ✓ Passed\n")

    print("4. Alignment fallback...")
    for N in [255, 256, 257, 1023, 1024, 1025]:
        test_argmax_alignment_fallback(N, torch.float32)
    print("   ✓ Passed\n")

    print("5. CUDA graphs...")
    test_argmax_cudagraphs(16, 32768, torch.float32)
    print("   ✓ Passed\n")

    print("6. Performance comparison...")
    for N in [1024, 4096, 16384, 32768, 65536, 131072, 201088, 262144]:
        test_argmax_performance(N)

    print("\n" + "=" * 70)
    print("✓ All tests passed!")
    print("=" * 70)
