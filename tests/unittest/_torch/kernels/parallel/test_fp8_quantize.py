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
import math
import os
import subprocess
import sys

import pytest
import torch
from parameterized import parameterized
from utils.util import (getSMVersion, isSM100Family,
                        skip_pre_blackwell_unittest, unittest_name_func)

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm.quantization.utils.fp8_utils import \
    per_token_quant_and_transform


def _dequant_fp8(input, scale, transpose_scale, block_m, block_n):
    input = input.to(torch.float)
    scale = scale.to(torch.float)
    if transpose_scale:
        scale = scale.t()
    output = torch.zeros_like(input)
    m, n = input.shape
    m_tile = 128 if block_m else 1
    n_tile = 128 if block_n else 1

    if m_tile == 1:
        assert n % 16 == 0, "n must be divisible by 16"
        total_blocks = math.ceil(n / 128)
        for block in range(total_blocks):
            # Calculate start position in 2D array
            start_col = block * 128
            end_col = min(start_col + 128, n)
            output[:, start_col:
                   end_col] = input[:, start_col:end_col] * scale[:,
                                                                  block].view(
                                                                      -1, 1)

    elif n_tile == 1:
        assert m % 16 == 0, "m must be divisible by 16"
        total_blocks = math.ceil(m / 128)
        for block in range(total_blocks):
            # Calculate start position in 2D array
            start_row = block * 128
            end_row = min(start_row + 128, m)
            output[start_row:end_row, :] = input[start_row:end_row, :] * scale[
                block, :]
    else:
        assert n % 16 == 0, "n must be divisible by 16"
        assert m % 16 == 0, "m must be divisible by 16"
        n_blocks = math.ceil(n / 128)
        m_blocks = math.ceil(m / 128)
        for i in range(n_blocks):
            for j in range(m_blocks):
                start_row = j * 128
                end_row = min(start_row + 128, m)
                start_col = i * 128
                end_col = min(start_col + 128, n)
                output[start_row:end_row,
                       start_col:end_col] = input[start_row:end_row,
                                                  start_col:end_col] * scale[j,
                                                                             i]
    return output


@pytest.mark.skipif(
    getSMVersion() != 100 and getSMVersion() != 90,
    reason="Only test on Blackwell and Hopper",
)
@pytest.mark.parametrize("k", [576, 256, 32])
@pytest.mark.parametrize(
    "m",
    [4, 16, 256],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16],
)
def test_fp8_quantize_blackwell(dtype, m, k):
    torch.random.manual_seed(0)
    # TODO: make sure there is no padding for now
    assert m % 4 == 0, "Disable padding for now"
    a = torch.randn((m, k), device='cuda', dtype=dtype)
    fp8_a, fp8_a_scale = torch.ops.trtllm.fp8_quantize_1x128(a)
    fp8_a_scale = fp8_a_scale.view(-1,
                                   fp8_a.shape[0])  # transpose the scale view
    a_dequant = _dequant_fp8(fp8_a, fp8_a_scale, True, False, True)

    torch.testing.assert_close(a_dequant.cpu().to(torch.float32),
                               a.cpu().to(torch.float32),
                               atol=1e-1,
                               rtol=1e-1)


@pytest.mark.skipif(
    getSMVersion() != 100 and getSMVersion() != 90,
    reason="Only test on Blackwell and Hopper",
)
@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_fp8_quantize_1x128_vectorized_matches_elementwise(use_ue8m0):
    # A 16-byte aligned input takes the vectorized kernel, one 4 bytes past the
    # boundary the element-wise kernel; both give the same bytes and scales.
    # K = 576 ends in a partial group, M = 37 pads the scale rows.
    m, k = 37, 576
    torch.random.manual_seed(0)
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    a_offset = torch.empty(m * k + 2, device='cuda',
                           dtype=torch.bfloat16)[2:].view(m, k)
    a_offset.copy_(a)
    fp8_a, scale_a = torch.ops.trtllm.fp8_quantize_1x128(a, use_ue8m0)
    fp8_b, scale_b = torch.ops.trtllm.fp8_quantize_1x128(a_offset, use_ue8m0)
    assert torch.equal(fp8_a.view(torch.uint8), fp8_b.view(torch.uint8))
    # Hopper returns the scale buffer with unwritten padding rows.
    num_blocks, m_padded = (k + 127) // 128, (m + 3) // 4 * 4
    rows = m if scale_a.numel() == num_blocks * m else m_padded

    def written(scale):
        return scale.flatten()[:num_blocks * rows].view(num_blocks, rows)[:, :m]

    assert torch.equal(written(scale_a), written(scale_b))


def mxfp8_quantize_check_accuracy(a, b, atol, rtol, percent):
    if torch.any(torch.isnan(a)):
        raise Exception("NaN in a")
    if torch.any(torch.isnan(b)):
        raise Exception("NaN in b")
    assert a.shape == b.shape
    left = torch.abs(a - b)
    right = atol + rtol * torch.abs(b)
    count = torch.sum(left > right)
    mismatch_percent = count / a.numel()
    if mismatch_percent > 1 - percent:
        raise Exception("Mismatch percentage is %f for rtol %f" %
                        (mismatch_percent, rtol))


@parameterized.expand(list([[1, 1024, torch.half, True],
                            [2, 512, torch.bfloat16, True],
                            [16, 512, torch.half, True],
                            [16, 512, torch.half, False],
                            [1024, 512, torch.half, False],
                            [1024, 512, torch.half, False]]),
                      name_func=unittest_name_func)
@skip_pre_blackwell_unittest
def test_mxfp8_quantize_torch_host(m, k, dtype, is_sf_swizzled_layout):
    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) * 16).cpu().contiguous()

    a_fp8, a_sf = torch.ops.tensorrt_llm.quantize_mxe4m3_host(
        a, is_sf_swizzled_layout)

    a_pt = torch.ops.tensorrt_llm.dequantize_mxe4m3_host(
        a_fp8.view(torch.uint8), a_sf.view(torch.uint8), is_sf_swizzled_layout)

    torch.cuda.synchronize()

    mxfp8_quantize_check_accuracy(a_pt, a, 8, 0, 0.999)


@parameterized.expand(list([[1, 1024, torch.half, True],
                            [2, 512, torch.bfloat16, True],
                            [16, 512, torch.half, True],
                            [16, 512, torch.half, False],
                            [1024, 512, torch.half, False],
                            [1024, 512, torch.half, False]]),
                      name_func=unittest_name_func)
@skip_pre_blackwell_unittest
def test_mxfp8_quantize_torch_device(m, k, dtype, is_sf_swizzled_layout):
    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) *
         16).to(dtype).cuda().contiguous()

    # Quantize it on device.
    a_fp8, a_sf = torch.ops.trtllm.mxfp8_quantize(a, is_sf_swizzled_layout, 32)

    # Dequantize it on host.
    a_pt = torch.ops.tensorrt_llm.dequantize_mxe4m3_host(
        a_fp8.cpu().view(torch.uint8),
        a_sf.cpu().view(torch.uint8), is_sf_swizzled_layout)

    torch.cuda.synchronize()

    mxfp8_quantize_check_accuracy(a_pt.cpu().to(torch.float32),
                                  a.cpu().to(torch.float32), 8, 0, 0.999)


@pytest.mark.parametrize("m", [1, 2, 16, 1024])
@pytest.mark.parametrize("k", [1568])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@pytest.mark.parametrize("alignment", [64, 128])
@skip_pre_blackwell_unittest
def test_mxfp8_quantize_alignment_torch_device(m, k, dtype,
                                               is_sf_swizzled_layout,
                                               alignment):
    torch.random.manual_seed(0)
    a = (torch.randn([m, k], dtype=torch.float) *
         16).to(dtype).cuda().contiguous()
    padded_k = ((k + alignment - 1) // alignment) * alignment

    # Quantize it on device.
    a_fp8, a_sf = torch.ops.trtllm.mxfp8_quantize(a, is_sf_swizzled_layout,
                                                  alignment)
    assert a_fp8.shape[1] == padded_k

    # Dequantize it on host.
    a_pt = torch.ops.tensorrt_llm.dequantize_mxe4m3_host(
        a_fp8.cpu().view(torch.uint8),
        a_sf.cpu().view(torch.uint8), is_sf_swizzled_layout)

    # Check if the bits of paddings are zero.
    paddings = a_fp8.view(torch.int8)[:, k:]
    assert torch.all(paddings == 0), "Paddings should be zero"

    torch.cuda.synchronize()

    mxfp8_quantize_check_accuracy(a_pt[:, :k].cpu().to(torch.float32),
                                  a.cpu().to(torch.float32), 8, 0, 0.999)


@pytest.mark.parametrize("is_sf_swizzled_layout, alignment", [(False, 512),
                                                              (True, 32)])
@skip_pre_blackwell_unittest
def test_mxfp8_quantize_zero_rows(is_sf_swizzled_layout, alignment):
    """No rows: empty outputs, and no launch error left for the next call."""
    k = 2880
    torch.random.manual_seed(0)
    a = torch.randn([4, k], dtype=torch.bfloat16, device="cuda")
    ref_fp8, ref_sf = torch.ops.trtllm.mxfp8_quantize(a, is_sf_swizzled_layout,
                                                      alignment)

    empty = torch.empty([0, k], dtype=torch.bfloat16, device="cuda")
    empty_fp8, empty_sf = torch.ops.trtllm.mxfp8_quantize(
        empty, is_sf_swizzled_layout, alignment)
    assert empty_fp8.shape == (0, ref_fp8.shape[1])
    assert empty_sf.numel() == 0

    # A launch error left pending by the empty call is raised by the next
    # kernel launch, here torch.equal's.
    a_fp8, a_sf = torch.ops.trtllm.mxfp8_quantize(a, is_sf_swizzled_layout,
                                                  alignment)
    assert torch.equal(a_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(a_sf, ref_sf)


@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("is_sf_swizzled_layout", [True, False])
@skip_pre_blackwell_unittest
def test_mxfp8_quantize_tiny_block_is_finite(dtype, is_sf_swizzled_layout):
    """A near-zero 32-element block must not quantize to NaN.

    The UE8M0 scale bottoms out at 2**-127, which is *subnormal* in fp32.
    Deriving the output scale as a flush-to-zero reciprocal of that decoded
    float yields +inf, so every element of the block becomes 0 * inf = NaN.
    Any block whose amax lands in (0, 448 * 2**-127] hits it -- in practice a
    near-zero SwiGLU block in an MXFP8 MoE intermediate, which turned a whole
    token's logits into NaN. The exactly-zero block was already handled, so it
    is covered here only as the neighbouring case.
    """
    block_amax_at_threshold = 448.0 * 2.0**-127
    amaxes = [
        0.0,
        block_amax_at_threshold * 0.1,
        block_amax_at_threshold * 0.5,
        block_amax_at_threshold,
        block_amax_at_threshold * 2.0,
        1.0,
    ]

    k = 32 * len(amaxes)
    a = torch.zeros([1, k], dtype=torch.float)
    for block, amax in enumerate(amaxes):
        a[0, block * 32] = amax
    a = a.to(dtype).cuda().contiguous()

    a_fp8, _ = torch.ops.trtllm.mxfp8_quantize(a, is_sf_swizzled_layout, 32)
    torch.cuda.synchronize()

    a_f32 = a_fp8.to(torch.float32)
    assert torch.isfinite(a_f32).all(), (
        "MXFP8 quantization produced non-finite values for near-zero blocks: "
        f"{a_f32}")

    # Finite is not enough: a kernel that zeroed every tiny block would also pass. Blocks above
    # the threshold must keep their signal; only the blocks at or below it may flush to zero.
    block_heads = a_f32[0, ::32]
    assert block_heads[5] != 0, "a block with amax 1.0 lost its value"
    if dtype == torch.bfloat16:
        # 2x the threshold is representable in bfloat16 (it flushes to zero in half).
        assert block_heads[
            4] != 0, "a block just above the threshold lost its value"


# Runs mxfp8_quantize with TRTLLM_DISABLE_MXFP8_QUANT_TILE128X4=1 and
# TRTLLM_DISABLE_MXFP8_QUANT_16ELT=1 (the 8-element path) on the inputs
# _mxfp8_edge_inputs regenerates from its fixed seed (argv[1] is this file).
# The switches are read once per process, so the reference needs its own
# process.
_MXFP8_8ELT_CHILD = """
import importlib.util
import pathlib
import sys
import torch
import tensorrt_llm  # noqa: F401
test_file = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(test_file.parents[3]))
spec = importlib.util.spec_from_file_location("_mxfp8_edge_cases", test_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = {}
for name, (x, swizzled, alignment) in module._mxfp8_edge_inputs().items():
    q, sf = torch.ops.trtllm.mxfp8_quantize(x.cuda(), swizzled, alignment)
    out[name] = (q.view(torch.uint8).cpu(), sf.view(torch.uint8).cpu())
torch.save(out, sys.argv[2])
"""


def _mxfp8_edge_inputs():
    """Normal, all-zero-block, E8M0-underflow (tiny) and +-inf inputs.

    Includes padded rows and scale columns. On SM107 the 128x4 tile path runs
    for 1024 x 8192 and 2049 x 4096 (swizzled); the 16-element path runs from
    4096 rows on the shapes the SM107 row path does not take; the smaller
    shapes check the rows left on the 8-element path.
    """
    gen = torch.Generator().manual_seed(0)
    cases = {}
    for m, k in [(1, 6144), (127, 8192), (1024, 8192), (2049, 4096),
                 (4096, 2080), (4127, 1568)]:
        base = torch.randn((m, k), generator=gen) * 16
        for dtype, tiny_scale, huge_scale in [(torch.bfloat16, 2.0**-130,
                                               2.0**120),
                                              (torch.float16, 2.0**-20, 1e3)]:
            zeros = base.clone()
            zeros[::7] = 0
            zeros[:, 64:96] = 0
            huge = (base * huge_scale).to(dtype)
            huge.view(-1)[::4099] = float("inf")
            huge.view(-1)[7::8191] = float("-inf")
            inputs = {
                "normal": base.to(dtype),
                "zeros": zeros.to(dtype),
                "tiny": (base * tiny_scale).to(dtype),
                "huge": huge,
            }
            for kind, x in inputs.items():
                for swizzled in (True, False):
                    for alignment in (32, 64):
                        name = f"{dtype}_{m}x{k}_{kind}_{swizzled}_{alignment}"
                        cases[name] = (x, swizzled, alignment)
    return cases


@pytest.mark.skipif(getSMVersion() != 107,
                    reason="the tile and 16-element paths run on SM107 only")
@pytest.mark.skipif(
    os.environ.get("TRTLLM_DISABLE_MXFP8_QUANT_16ELT") == "1"
    or os.environ.get("TRTLLM_DISABLE_MXFP8_QUANT_TILE128X4") == "1",
    reason="the tile or 16-element path is disabled in this process")
def test_mxfp8_quantize_16elt_matches_8elt(tmp_path):
    """The tile and 16-element MXFP8 paths write the 8-element path's bytes."""
    subprocess.run(
        [
            sys.executable, "-c", _MXFP8_8ELT_CHILD,
            os.path.abspath(__file__),
            str(tmp_path / "ref.pt")
        ],
        env={
            **os.environ, "TRTLLM_DISABLE_MXFP8_QUANT_TILE128X4": "1",
            "TRTLLM_DISABLE_MXFP8_QUANT_16ELT": "1"
        },
        check=True,
        timeout=900,
    )
    ref = torch.load(tmp_path / "ref.pt")
    for name, (x, swizzled, alignment) in _mxfp8_edge_inputs().items():
        q, sf = torch.ops.trtllm.mxfp8_quantize(x.cuda(), swizzled, alignment)
        ref_q, ref_sf = ref[name]
        assert torch.equal(q.view(torch.uint8).cpu(), ref_q), name
        assert torch.equal(sf.view(torch.uint8).cpu(), ref_sf), name


def _run_megamoe_prepare(hidden_states, token_selected_experts,
                         token_final_scales):
    m, k = hidden_states.shape
    top_k = token_selected_experts.shape[1]

    ref_x, ref_x_sf_u8 = torch.ops.trtllm.mxfp8_quantize(
        hidden_states, False, 32)
    ref_x_sf = ref_x_sf_u8.view(m, k // 32).view(torch.int32)

    buf_rows = m + 3
    x_out = torch.empty((buf_rows, k), dtype=torch.float8_e4m3fn, device="cuda")
    x_sf_out = torch.empty((buf_rows, k // 128),
                           dtype=torch.int32,
                           device="cuda")
    topk_idx_out = torch.empty((buf_rows, top_k),
                               dtype=torch.int64,
                               device="cuda")
    topk_weights_out = torch.empty((buf_rows, top_k),
                                   dtype=torch.float32,
                                   device="cuda")

    torch.ops.trtllm.megamoe_prepare(hidden_states, token_selected_experts,
                                     token_final_scales, x_out, x_sf_out,
                                     topk_idx_out, topk_weights_out)
    torch.cuda.synchronize()

    assert torch.equal(x_out[:m].view(torch.uint8), ref_x.view(torch.uint8))
    assert torch.equal(x_sf_out[:m], ref_x_sf)
    assert torch.equal(topk_idx_out[:m], token_selected_experts.to(torch.int64))
    assert torch.equal(topk_weights_out[:m],
                       token_final_scales.to(torch.float32))


@pytest.mark.parametrize("m", [1, 7, 128])
@pytest.mark.parametrize("k", [128, 512])
@pytest.mark.parametrize("top_k", [1, 6])
@skip_pre_blackwell_unittest
def test_megamoe_prepare_matches_mxfp8_quantize(m, k, top_k):
    torch.random.manual_seed(123)
    hidden_states = (torch.randn([m, k], dtype=torch.float) * 16).to(
        torch.bfloat16).cuda().contiguous()
    token_selected_experts = torch.randint(0,
                                           384, (m, top_k),
                                           dtype=torch.int32,
                                           device="cuda")
    token_final_scales = torch.randn((m, top_k),
                                     dtype=torch.float32,
                                     device="cuda")

    _run_megamoe_prepare(hidden_states, token_selected_experts,
                         token_final_scales)


@pytest.mark.parametrize("expert_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_dtype",
                         [torch.float32, torch.float16, torch.bfloat16])
@skip_pre_blackwell_unittest
def test_megamoe_prepare_accepts_supported_topk_dtypes(expert_dtype,
                                                       scale_dtype):
    torch.random.manual_seed(123)
    m, k, top_k = 5, 256, 3
    hidden_states = (torch.randn([m, k], dtype=torch.float) * 16).to(
        torch.bfloat16).cuda().contiguous()
    token_selected_experts = torch.randint(0,
                                           384, (m, top_k),
                                           dtype=expert_dtype,
                                           device="cuda")
    token_final_scales = torch.randn((m, top_k),
                                     dtype=scale_dtype,
                                     device="cuda")

    _run_megamoe_prepare(hidden_states, token_selected_experts,
                         token_final_scales)


@skip_pre_blackwell_unittest
def test_megamoe_prepare_allows_zero_tokens():
    k, top_k = 256, 3
    hidden_states = torch.empty((0, k), dtype=torch.bfloat16, device="cuda")
    token_selected_experts = torch.empty((0, top_k),
                                         dtype=torch.int32,
                                         device="cuda")
    token_final_scales = torch.empty((0, top_k),
                                     dtype=torch.float32,
                                     device="cuda")
    x_out = torch.empty((1, k), dtype=torch.float8_e4m3fn, device="cuda")
    x_sf_out = torch.empty((1, k // 128), dtype=torch.int32, device="cuda")
    topk_idx_out = torch.empty((1, top_k), dtype=torch.int64, device="cuda")
    topk_weights_out = torch.empty((1, top_k),
                                   dtype=torch.float32,
                                   device="cuda")

    torch.ops.trtllm.megamoe_prepare(hidden_states, token_selected_experts,
                                     token_final_scales, x_out, x_sf_out,
                                     topk_idx_out, topk_weights_out)
    torch.cuda.synchronize()


@pytest.mark.skipif(
    getSMVersion() != 103 and getSMVersion() != 90,
    reason="Only test on Blackwell and Hopper",
)
@pytest.mark.parametrize("k", [128, 256, 512])
@pytest.mark.parametrize("m", [4, 16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fp8_quantize_ue8m0_vs_triton(dtype, m, k):
    """Test fp8_quantize_1x128 with use_ue8m0=True against Triton reference."""
    torch.random.manual_seed(42)

    # Ensure alignment requirements
    assert m % 4 == 0, "m must be divisible by 4"
    assert k % 128 == 0, "k must be divisible by 128"

    # Create input tensor
    input_tensor = torch.randn((m, k), device='cuda', dtype=dtype)

    # CUDA version with UE8M0
    from tensorrt_llm.quantization.utils import fp8_utils
    cuda_fp8, cuda_scale_float = fp8_utils.fp8_quantize_1x128_sf_transpose(
        input_tensor, use_ue8m0=True)

    # Triton reference with UE8M0
    triton_fp8, triton_scale_int32 = per_token_quant_and_transform(
        input_tensor.clone(), quant_group_size=128, scale_ue8m0=True)

    # Convert CUDA float32 scale to int32 packed format for comparison
    cuda_scale_int32 = fp8_utils.transform_sf_into_required_layout(
        sf=cuda_scale_float,
        mn=m,
        k=k,
        recipe=(1, 1, 128),
        num_groups=None,
        is_sfa=False)

    # Compare quantized FP8 values (should match within FP8 precision)
    torch.testing.assert_close(
        cuda_fp8.to(torch.float32),
        triton_fp8.to(torch.float32),
        atol=1.0,
        rtol=0.01,
        msg=f"FP8 quantized values mismatch for shape ({m}, {k})")

    # Compare packed int32 scales by decoding to float
    def decode_ue8m0_int32_to_float(int32_tensor):
        """Decode int32 packed UE8M0 scales to float32. Formula: value = 2^(exponent - 127)
        """
        # Extract 4 bytes from each int32
        b0 = (int32_tensor >> 0) & 0xFF
        b1 = (int32_tensor >> 8) & 0xFF
        b2 = (int32_tensor >> 16) & 0xFF
        b3 = (int32_tensor >> 24) & 0xFF

        # Decode: value = 2^(exponent - 127)
        s0 = torch.pow(2.0, b0.float() - 127.0)
        s1 = torch.pow(2.0, b1.float() - 127.0)
        s2 = torch.pow(2.0, b2.float() - 127.0)
        s3 = torch.pow(2.0, b3.float() - 127.0)

        return torch.stack([s0, s1, s2, s3], dim=-1)

    cuda_scales_decoded = decode_ue8m0_int32_to_float(cuda_scale_int32)
    triton_scales_decoded = decode_ue8m0_int32_to_float(triton_scale_int32)

    # Compare: values should match, or both be tiny (< 1e-10 means zero-block)
    torch.testing.assert_close(
        cuda_scales_decoded,
        triton_scales_decoded,
        atol=1e-10,
        rtol=0.01,
        msg=f"UE8M0 decoded scales mismatch for shape ({m}, {k})")


# ---------------------------------------------------------------------------
# Tests for fp8_quantize_1x128_packed_ue8m0 (SM100 fused quant+pack)
# ---------------------------------------------------------------------------

# The op guards on the C++ isSM100Family() (SM100-109), which is wider than the
# utils.util helper of the same name. The Triton comparisons further down keep
# using that helper: they are limited to the archs Triton can target, not to the
# archs the op supports.
skip_if_not_sm100_family = pytest.mark.skipif(
    not 100 <= getSMVersion() < 110,
    reason="fp8_quantize_1x128_packed_ue8m0 is SM100-family only. "
    "Current SM is %d." % getSMVersion(),
)


def _decode_packed_int32_ue8m0(packed_int32):
    """Decode each packed int32 into four UE8M0 exponent bytes."""
    b0 = (packed_int32 >> 0) & 0xFF
    b1 = (packed_int32 >> 8) & 0xFF
    b2 = (packed_int32 >> 16) & 0xFF
    b3 = (packed_int32 >> 24) & 0xFF
    return torch.stack([b0, b1, b2, b3], dim=-1)


def _legacy_packed_to_r128c4(packed_int32, m, num_quant_sf_k, sf_replication=1):
    """Convert packed quant scales to replicated R128c4 consumer slots."""
    num_packed_quant_sf_k = (num_quant_sf_k + 3) // 4
    m_padded = (m + 127) // 128 * 128
    num_output_sf_k = num_quant_sf_k * sf_replication
    num_packed_output_sf_k = (num_output_sf_k + 3) // 4
    expected = torch.zeros((m_padded * num_packed_output_sf_k * 4),
                           dtype=torch.uint8,
                           device=packed_int32.device)

    logical = _decode_packed_int32_ue8m0(packed_int32.contiguous().view(
        torch.int32)).reshape(m, num_packed_quant_sf_k * 4)[:, :num_quant_sf_k]
    logical = logical.repeat_interleave(sf_replication, dim=1)

    m_idx = torch.arange(m, device=packed_int32.device,
                         dtype=torch.int64).view(-1, 1)
    sf_k_idx = torch.arange(num_output_sf_k,
                            device=packed_int32.device,
                            dtype=torch.int64).view(1, -1)
    offsets = (((m_idx // 128 * num_packed_output_sf_k + sf_k_idx // 4) * 32 +
                m_idx % 32) * 4 + (m_idx % 128) // 32) * 4 + sf_k_idx % 4
    expected[offsets.flatten()] = logical.flatten().to(torch.uint8)
    return expected


@skip_if_not_sm100_family
@pytest.mark.parametrize("m,k", [
    (1, 128),
    (3, 256),
    (4, 512),
    (7, 512),
    (31, 384),
    (32, 512),
    (33, 640),
    (16, 7168),
    (127, 4096),
    (128, 512),
    (129, 512),
    (1024, 7168),
    pytest.param(262141, 128, id="grid-y-overflow"),
])
def test_fp8_quantize_1x128_packed_ue8m0_r128c4(m, k):
    """K128 scales are replicated into K32-addressable R128c4 slots."""
    from tensorrt_llm.quantization.utils import fp8_utils

    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)

    fused_fp8, fused_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
        x, True)

    # Legacy quantization is the value/scale reference. Convert its MN-major
    # packed scales to the standard byte layout for a physical-layout check.
    ref_fp8, ref_scale = torch.ops.trtllm.fp8_quantize_1x128(x, use_ue8m0=True)
    ref_packed = fp8_utils.get_col_major_tma_aligned_packed_tensor(
        ref_scale[:, :m].t().contiguous().to(torch.float32))
    num_quant_sf_k = (k + 127) // 128
    expected_scale = _legacy_packed_to_r128c4(ref_packed,
                                              m,
                                              num_quant_sf_k,
                                              sf_replication=4)

    assert torch.equal(fused_fp8.view(torch.uint8),
                       ref_fp8.view(torch.uint8)[:m]), \
        f"FP8 mismatch for ({m}, {k})"
    assert fused_scale.dtype == torch.uint8
    assert fused_scale.shape == expected_scale.shape
    assert torch.equal(fused_scale, expected_scale), \
        f"R128c4 UE8M0 mismatch for ({m}, {k})"


@skip_if_not_sm100_family
@pytest.mark.parametrize("m,k", [(1, 128), (33, 640)])
def test_fp8_quantize_1x128_packed_ue8m0_r128c4_zero_blocks(m, k):
    """All-zero blocks retain the legacy kernel's UE8M0 scale encoding."""
    from tensorrt_llm.quantization.utils import fp8_utils

    x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    fused_fp8, fused_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
        x, True)
    ref_fp8, ref_scale = torch.ops.trtllm.fp8_quantize_1x128(x, use_ue8m0=True)
    ref_packed = fp8_utils.get_col_major_tma_aligned_packed_tensor(
        ref_scale[:, :m].t().contiguous().to(torch.float32))
    expected_scale = _legacy_packed_to_r128c4(ref_packed,
                                              m,
                                              k // 128,
                                              sf_replication=4)

    assert torch.equal(fused_fp8.view(torch.uint8),
                       ref_fp8.view(torch.uint8)[:m])
    assert torch.equal(fused_scale, expected_scale)


@skip_if_not_sm100_family
@pytest.mark.parametrize("m,k", [
    (1, 128),
    (3, 256),
    (7, 512),
    (13, 7168),
    (127, 4096),
    (129, 640),
])
def test_fp8_quantize_1x128_packed_ue8m0_r128c4_padding_is_zero(m, k):
    """R128c4 M padding is initialized and every K32 slot is populated."""
    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    _, scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x, True)

    num_sf_k = k // 32
    num_packed_sf_k = (num_sf_k + 3) // 4
    valid = torch.zeros_like(scale, dtype=torch.bool)
    m_idx = torch.arange(m, device="cuda", dtype=torch.int64).view(-1, 1)
    sf_k_idx = torch.arange(num_sf_k, device="cuda",
                            dtype=torch.int64).view(1, -1)
    offsets = ((
        (m_idx // 128 * num_packed_sf_k + sf_k_idx // 4) * 32 + m_idx % 32) * 4
               + (m_idx % 128) // 32) * 4 + sf_k_idx % 4
    valid[offsets.flatten()] = True
    assert torch.count_nonzero(scale[~valid]).item() == 0


@skip_if_not_sm100_family
@pytest.mark.parametrize("use_r128c4_layout", [False, True])
@pytest.mark.parametrize("m,k,swiglu_limit", [
    (1, 128, None),
    (3, 256, None),
    (16, 1536, None),
    (32, 3072, None),
    (32, 7168, None),
    (7, 512, 7.0),
    pytest.param(262141, 128, None, id="grid-y-overflow"),
])
def test_silu_and_mul_fp8_quantize_1x128_packed_ue8m0_matches_separate(
        m, k, swiglu_limit, use_r128c4_layout):
    """Fused SwiGLU quantization should match separate SwiGLU and quantize."""
    torch.manual_seed(0)
    gate_up = torch.randn((m, 2 * k), device="cuda", dtype=torch.bfloat16)

    fused_fp8, fused_packed = torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(
        gate_up, swiglu_limit, use_r128c4_layout)

    swiglu = torch.ops.trtllm.silu_and_mul(gate_up, swiglu_limit=swiglu_limit)
    reference_fp8, reference_packed = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
        swiglu, use_r128c4_layout)

    assert torch.equal(fused_fp8.view(torch.uint8),
                       reference_fp8.view(torch.uint8))
    assert torch.equal(fused_packed.contiguous(), reference_packed.contiguous())


@pytest.mark.skipif(
    getSMVersion() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="The test requires SM107 and Rubin CuTe DSL support.")
@pytest.mark.parametrize("n,k", [(128, 128), (129, 256), (2112, 7168)])
def test_transform_k128_scales_to_cutedsl_mxfp8_layout(n, k):
    """Weight K128 scales are expanded over N rows and four K32 slots."""
    from tensorrt_llm.quantization.utils import fp8_utils

    num_n_blocks = math.ceil(n / 128)
    num_k_blocks = k // 128
    exponents = torch.arange(num_n_blocks * num_k_blocks,
                             device="cuda",
                             dtype=torch.float32).reshape(
                                 num_n_blocks, num_k_blocks)
    weight_scale = torch.pow(2.0, exponents.remainder(32) - 16)

    transformed = \
        fp8_utils.transform_k128_scales_to_cutedsl_mxfp8_layout(
            weight_scale, mn=n, k=k)

    per_row = weight_scale.repeat_interleave(128, dim=0)[:n]
    expected_ue8m0 = (per_row.contiguous().view(torch.int32) >> 23).to(
        torch.uint8).repeat_interleave(4, dim=1)
    expected = torch.ops.trtllm.block_scale_interleave(
        expected_ue8m0.contiguous())

    assert transformed.dtype == torch.uint8
    assert transformed.numel() == math.ceil(n / 128) * 128 * (k // 32)
    assert torch.equal(transformed, expected)


@skip_if_not_sm100_family
@pytest.mark.parametrize("m,k", [(3, 256), (7, 512), (127, 4096)])
def test_fp8_quantize_1x128_packed_ue8m0_legacy_layout(m, k):
    """The compatibility mode retains deep_gemm's packed SF contract."""
    from tensorrt_llm.quantization.utils import fp8_utils

    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    fused_fp8, fused_packed = \
        torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x, False)
    ref_fp8, ref_scale = torch.ops.trtllm.fp8_quantize_1x128(x, use_ue8m0=True)
    ref_packed = fp8_utils.get_col_major_tma_aligned_packed_tensor(
        ref_scale[:, :m].t().contiguous().to(torch.float32))

    assert torch.equal(fused_fp8.view(torch.uint8),
                       ref_fp8.view(torch.uint8)[:m])
    assert fused_packed.dtype == torch.int32
    assert torch.equal(fused_packed.contiguous(), ref_packed.contiguous())


# ---------------------------------------------------------------------------
# Tests for triton_fp8_quantize_1x128 (library Triton quant kernel)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not isSM100Family(),
    reason="Triton-vs-CUDA scale layout comparison requires SM100+. "
    "Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize("use_ue8m0", [True, False])
@pytest.mark.parametrize("k", [128, 256, 512, 576, 1024, 5120])
@pytest.mark.parametrize("m", [4, 16, 64, 256, 1024, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_triton_fp8_quantize_1x128_vs_cuda(dtype, m, k, use_ue8m0):
    """Validate triton_fp8_quantize_1x128 matches CUDA fp8_quantize_1x128.

    Both kernels perform 1x128 block-scale FP8 E4M3 quantization.  We compare:
      1. FP8 quantized values  (< 1% byte-level mismatch)
      2. Float32 scale tensors (match within FP tolerance)

    Tested with both use_ue8m0=True (power-of-2 scales) and False (raw scales).
    """
    from tensorrt_llm.quantization.utils.fp8_quantize import \
        triton_fp8_quantize_1x128

    torch.random.manual_seed(42)
    input_tensor = torch.randn((m, k), device='cuda', dtype=dtype)

    cuda_fp8, cuda_scale = torch.ops.trtllm.fp8_quantize_1x128(
        input_tensor, use_ue8m0=use_ue8m0)

    triton_fp8, triton_scale = triton_fp8_quantize_1x128(input_tensor,
                                                         use_ue8m0=use_ue8m0)

    # --- FP8 values ---
    cuda_u8 = cuda_fp8.view(torch.uint8)[:m, :k]
    triton_u8 = triton_fp8.view(torch.uint8)
    fp8_mismatch = torch.sum(cuda_u8 != triton_u8).item()
    fp8_total = cuda_u8.numel()
    fp8_mismatch_pct = fp8_mismatch / fp8_total * 100
    assert fp8_mismatch_pct < 1.0, (
        f"FP8 byte mismatch {fp8_mismatch_pct:.2f}% >= 1.0% "
        f"for shape ({m}, {k}) use_ue8m0={use_ue8m0}")

    # --- Scale values ---
    assert cuda_scale.shape == triton_scale.shape, (
        f"Scale shape mismatch: CUDA {cuda_scale.shape} vs "
        f"Triton {triton_scale.shape}")
    torch.testing.assert_close(
        triton_scale,
        cuda_scale,
        atol=1e-6,
        rtol=1e-3,
        msg=f"Scale mismatch for shape ({m}, {k}) use_ue8m0={use_ue8m0}")


@pytest.mark.skipif(
    not isSM100Family(),
    reason="Triton-vs-CUDA scale layout comparison requires SM100+. "
    "Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize("use_ue8m0", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_triton_fp8_quantize_1x128_large_m(dtype, use_ue8m0):
    """Stress-test with large M values typical of visual-gen / long-prefill.

    These are the shapes where the Triton kernel is expected to outperform
    CUDA by ~3x.  We still validate correctness here, not performance.
    """
    from tensorrt_llm.quantization.utils.fp8_quantize import \
        triton_fp8_quantize_1x128

    torch.random.manual_seed(42)

    for m, k in [(8192, 5120), (16384, 5120), (4096, 13824)]:
        input_tensor = torch.randn((m, k), device='cuda', dtype=dtype)

        cuda_fp8, cuda_scale = torch.ops.trtllm.fp8_quantize_1x128(
            input_tensor, use_ue8m0=use_ue8m0)
        triton_fp8, triton_scale = triton_fp8_quantize_1x128(
            input_tensor, use_ue8m0=use_ue8m0)

        cuda_u8 = cuda_fp8.view(torch.uint8)[:m, :k]
        triton_u8 = triton_fp8.view(torch.uint8)
        fp8_mismatch_pct = (torch.sum(cuda_u8 != triton_u8).item() /
                            cuda_u8.numel() * 100)
        assert fp8_mismatch_pct < 1.0, (
            f"FP8 mismatch {fp8_mismatch_pct:.2f}% for ({m}, {k}) "
            f"use_ue8m0={use_ue8m0}")

        assert cuda_scale.shape == triton_scale.shape
        torch.testing.assert_close(triton_scale,
                                   cuda_scale,
                                   atol=1e-6,
                                   rtol=1e-3,
                                   msg=f"Scale mismatch for shape ({m}, {k}) "
                                   f"use_ue8m0={use_ue8m0}")


@pytest.mark.no_xdist
@pytest.mark.skipif(
    getSMVersion() < 89,
    reason="triton_fp8_quantize_1x128 requires SM89+ (FP8 E4M3). "
    "Current SM is %d." % getSMVersion(),
)
@pytest.mark.parametrize("use_ue8m0", [True, False])
def test_triton_fp8_quantize_1x128_int64_offsets(use_ue8m0):
    """Verify 64-bit pointer arithmetic when m * k exceeds signed int32 max."""
    from tensorrt_llm.quantization.utils.fp8_quantize import triton_fp8_quantize_1x128

    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 9 * (1024**3):
        pytest.skip("Requires at least 9 GiB free GPU memory")

    m, k = 262_145, 8192  # row 262,144 starts at 262,144 * 8192 = 2^31 > INT32_MAX
    x = torch.zeros((m, k), device='cuda', dtype=torch.bfloat16)
    g = torch.Generator(device='cuda').manual_seed(42)
    row_first = torch.randn((1, k), generator=g, device='cuda',
                            dtype=torch.bfloat16) * 1.5
    row_last = torch.randn((1, k), generator=g, device='cuda',
                           dtype=torch.bfloat16) * 3.5 + 0.5
    x[0] = row_first[0]
    x[-1] = row_last[0]

    ref_first_fp8, ref_first_scale = triton_fp8_quantize_1x128(
        row_first, use_ue8m0=use_ue8m0)
    ref_last_fp8, ref_last_scale = triton_fp8_quantize_1x128(
        row_last, use_ue8m0=use_ue8m0)

    out_fp8, out_scale = triton_fp8_quantize_1x128(x, use_ue8m0=use_ue8m0)

    assert torch.equal(out_fp8[0].view(torch.uint8),
                       ref_first_fp8[0].view(torch.uint8))
    assert torch.equal(out_fp8[-1].view(torch.uint8),
                       ref_last_fp8[0].view(torch.uint8))
    torch.testing.assert_close(out_scale[:, 0],
                               ref_first_scale[:, 0],
                               atol=0.0,
                               rtol=0.0)
    torch.testing.assert_close(out_scale[:, -1],
                               ref_last_scale[:, 0],
                               atol=0.0,
                               rtol=0.0)


# ---------------------------------------------------------------------------
# Round-trip tests for inverse_transform_sf / unpack_col_major_tma_aligned_packed_tensor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mn,k", [
    (256, 256),
    (384, 512),
    (1024, 5120),
    (768, 13824),
    (5120, 5120),
])
def test_unpack_col_major_tma_aligned_round_trip(mn, k):
    """Pack then unpack should recover the original float32 UE8M0 tensor."""
    from tensorrt_llm.quantization.utils.fp8_utils import (
        get_col_major_tma_aligned_packed_tensor,
        unpack_col_major_tma_aligned_packed_tensor)

    # Build a random UE8M0 scale tensor: 2^exp where exp in [-10, 10].
    exponents = torch.randint(-10, 11, (mn, k), device='cuda')
    original = torch.pow(2.0, exponents.float())

    packed = get_col_major_tma_aligned_packed_tensor(original)
    recovered = unpack_col_major_tma_aligned_packed_tensor(packed, mn, k)

    torch.testing.assert_close(recovered,
                               original,
                               atol=0.0,
                               rtol=0.0,
                               msg=f"Round-trip failed for ({mn}, {k})")


@pytest.mark.parametrize("out_features,in_features", [
    (256, 256),
    (384, 512),
    (1024, 5120),
    (768, 13824),
    (5120, 5120),
])
def test_inverse_transform_sf_round_trip(out_features, in_features):
    """transform_sf → inverse_transform_sf should recover block-scale grid."""
    from tensorrt_llm.quantization.utils.fp8_utils import (
        inverse_transform_sf, transform_sf_into_required_layout)

    block_size = 128
    nb_m = math.ceil(out_features / block_size)
    nb_k = math.ceil(in_features / block_size)

    exponents = torch.randint(-10, 11, (nb_m, nb_k), device='cuda')
    original_scale = torch.pow(2.0, exponents.float())

    packed = transform_sf_into_required_layout(
        original_scale.clone(),
        mn=out_features,
        k=in_features,
        recipe=(1, 128, 128),
        is_sfa=False,
    )

    recovered = inverse_transform_sf(
        packed,
        mn=out_features,
        k=in_features,
        block_size=block_size,
    )

    torch.testing.assert_close(
        recovered,
        original_scale,
        atol=0.0,
        rtol=0.0,
        msg=f"inverse_transform_sf failed for ({out_features}, {in_features})")
