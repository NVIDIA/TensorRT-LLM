# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from tensorrt_llm._torch.modules.qwen4_exp.ple import _gather_pinned_embedding_kernel
from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton_fp8_block_scale import (
    _fused_moe_bf16act_fp8w_kernel,
)
from tensorrt_llm._torch.triton_fp8 import fp8_to_bf16


@triton.jit
def _decode_kernel(src, dst, N: tl.constexpr):
    offsets = tl.arange(0, N)
    tl.store(dst + offsets, fp8_to_bf16(tl.load(src + offsets)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_raw_byte_decode_is_exact() -> None:
    src = torch.arange(256, dtype=torch.uint8, device="cuda")
    expected = src.view(torch.float8_e4m3fn).to(torch.bfloat16)
    decoded = torch.empty_like(expected)
    _decode_kernel[(1,)](src, decoded, N=256)
    assert torch.equal(decoded.isnan(), expected.isnan())
    finite = ~expected.isnan()
    # Compare bits to cover signed zeros.
    assert torch.equal(decoded[finite].view(torch.int16), expected[finite].view(torch.int16))


def _compile(kernel, sm: int, types: dict, constexprs: dict) -> None:
    signature = dict.fromkeys(kernel.arg_names, "i32") | dict.fromkeys(constexprs, "constexpr")
    source = ASTSource(kernel, signature | types, constexprs)
    triton.compile(source, target=GPUTarget("cuda", sm, 32))


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm, fp8", [(86, "u8"), (89, "fp8e4nv")])
def test_moe_gemm_compiles(sm: int, fp8: str) -> None:
    types = dict(a_ptr="*bf16", b_ptr=f"*{fp8}", c_ptr="*bf16", b_scale_ptr="*fp32")
    types |= dict(topk_weights_ptr="*fp32", sorted_token_ids_ptr="*i32")
    types |= dict(expert_ids_ptr="*i32", num_tokens_post_padded_ptr="*i32")
    constexprs = dict(group_n=128, group_k=128, top_k=1, compute_type=tl.bfloat16)
    constexprs |= dict(MUL_ROUTED_WEIGHT=True, FUSE_TOPK_REDUCE=True, REDUCE_TOPK=8)
    constexprs |= _fused_moe_bf16act_fp8w_kernel.configs[0].kwargs
    _compile(_fused_moe_bf16act_fp8w_kernel.fn, sm, types, constexprs)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm, native", [(86, False), (89, True)])
def test_ple_gather_compiles(sm: int, native: bool) -> None:
    types = dict(weight_ptr="i64", ids_ptr="*i32", output_ptr="*bf16", weight_scale="fp32")
    constexprs = dict(is_fp8=True, fp8_native=native, apply_weight_scale=True, BLOCK_D=256)
    _compile(_gather_pinned_embedding_kernel, sm, types, constexprs)
