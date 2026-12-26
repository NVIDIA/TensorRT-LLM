# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the paired QKVG mainloop and tail stores against the single-CTA MXFP8 projection."""

import pytest
import torch

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm  # noqa: E402
from _validating import assert_within_ulp  # noqa: E402

pytestmark = on_sm(103)


@pytest.mark.parametrize(("rows", "pdl"), [(198, False), (237, True)])
def test_paired_qkvg_matches_native(rows: int, pdl: bool) -> None:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (
        mxfp8_lowm_gemm as native,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_qkvg_paired import (
        Mxfp8QkvgPairedGemmKernel,
    )

    n, k = 1024, 4096
    tile = native.mid_mma_n_for(rows)
    groups = (rows + 127) // 128
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9842)
    x = torch.randn(rows, k, generator=gen, device=device, dtype=torch.bfloat16)
    w = torch.randint(256, (n, k), generator=gen, device=device, dtype=torch.uint8)
    w.bitwise_and_(0xFE)
    w = w.view(torch.float8_e4m3fn)
    ws = torch.randint(115, 125, (n * k // 32,), generator=gen, device=device, dtype=torch.uint8)
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(k // 128 * groups * 512, device=device, dtype=torch.uint8)
    result, expected = (torch.empty(rows, n, device=device, dtype=x.dtype) for _ in range(2))
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    types = (
        cutlass.Float8E4M3FN,
        cutlass.Float8E4M3FN,
        cutlass.Uint8,
        cutlass.Uint8,
        cutlass.BFloat16,
    )
    ptr = native._gmem_ptr
    compile_args = (*[native._dummy_ptr(dtype) for dtype in types], cutlass.Int32(1), stream)
    plan = native._build_mid_tactic(rows, n, k, 1)
    # Compile the original single-CTA provider independently of production tactic selection.
    parent = cute.compile(native.Mxfp8MidMGemmKernel(n, k, plan, pdl), *compile_args)
    paired = cute.compile(Mxfp8QkvgPairedGemmKernel(n, k, tile, pdl), *compile_args)
    inputs = tuple(ptr(t, v) for t, v in zip(types[:-1], (w, codes, scales, ws), strict=True))
    q = native._compiled_mid_quant(k, groups, pdl)

    def quantize() -> None:
        q(
            ptr(cutlass.BFloat16, x),
            ptr(types[0], codes),
            ptr(cutlass.Uint8, scales),
            cutlass.Int32(rows),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )

    def run_paired() -> None:
        quantize()
        paired(
            *inputs,
            ptr(types[-1], result),
            cutlass.Int32(rows),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )

    run_paired()
    parent(*inputs, ptr(types[-1], expected), cutlass.Int32(rows), stream)
    assert_within_ulp(result, expected, element_ulp=2.0, rms_ulp=0.5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_paired()
    x.neg_()
    quantize()
    parent(*inputs, ptr(types[-1], expected), cutlass.Int32(rows), stream)
    result.fill_(float("nan"))
    graph.replay()
    assert_within_ulp(result, expected, element_ulp=2.0, rms_ulp=0.5)
