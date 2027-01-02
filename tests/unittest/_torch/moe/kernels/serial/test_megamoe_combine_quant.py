# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the register-level MegaMoE combine quantizer without distributed setup."""

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell UE8M0 conversion",
)
def test_mxfp8_combine_scale_floor() -> None:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_epilogue import (  # noqa: E501
        QuantImpl,
    )
    from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import CombineFormat

    class CombineProbe:
        def __init__(self) -> None:
            self.quant = QuantImpl(CombineFormat.parse("32e4m3xe8m0"), "regs_in_thread")

        @cute.jit
        def __call__(
            self, x: cute.Tensor, data: cute.Tensor, codes: cute.Tensor, stream: cuda.CUstream
        ):
            self.kernel(x, data, codes).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

        @cute.kernel
        def kernel(self, x: cute.Tensor, data: cute.Tensor, codes: cute.Tensor):
            lane = cute.arch.thread_idx()[0]
            block = cute.make_rmem_tensor((32,), cutlass.BFloat16)
            for i in cutlass.range_constexpr(32):
                block[i] = x[lane, i]
            values, sf = self.quant(block)
            raw = cute.recast_tensor(values, cutlass.Uint8)
            for i in cutlass.range_constexpr(32):
                data[lane, i] = raw[i]
            codes[lane] = cute.recast_tensor(sf, cutlass.Uint8)[0]

    CombineProbe.kernel.set_name_prefix(
        CombineProbe.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    x = torch.full((32, 32), 256.0, dtype=torch.bfloat16, device="cuda")
    x[::2] = 2.0**-120
    data = torch.empty_like(x, dtype=torch.uint8)
    codes = torch.empty(32, dtype=torch.uint8, device="cuda")
    args = [from_dlpack(t, assumed_align=16) for t in (x, data, codes)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(CombineProbe(), *args, stream)
    compiled(*args, stream)
    # The floor reconstructs as 128 * 2**-127. An exponent-only reciprocal gives 96.
    assert codes.tolist() == [0, 127] * 16
    decoded = data.cpu().view(torch.float8_e4m3fn).double()
    scales = torch.tensor([2.0**-127, 1.0] * 16, dtype=torch.float64)
    assert torch.equal(decoded * scales[:, None], x.cpu().double())
