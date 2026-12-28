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


def _compile(kernel, sm: int, pointers: dict, constexprs: dict) -> None:
    signature = {name: "i32" for name in kernel.arg_names}
    signature |= pointers | {name: "constexpr" for name in constexprs}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    triton.compile(source, target=GPUTarget("cuda", sm, 32))


# Compiling needs no GPU of the target architecture.
SM_AND_FP8_TYPE = [(80, "u8"), (86, "u8"), (89, "fp8e4nv"), (120, "fp8e4nv")]


@pytest.mark.parametrize("sm, fp8_type", SM_AND_FP8_TYPE)
@pytest.mark.parametrize("fuse_topk_reduce", [False, True])
def test_moe_gemm_compiles(sm: int, fp8_type: str, fuse_topk_reduce: bool) -> None:
    pointers = {
        "a_ptr": "*bf16",
        "b_ptr": f"*{fp8_type}",
        "c_ptr": "*bf16",
        "b_scale_ptr": "*fp32",
        "topk_weights_ptr": "*fp32",
        "sorted_token_ids_ptr": "*i32",
        "expert_ids_ptr": "*i32",
        "num_tokens_post_padded_ptr": "*i32",
    }
    constexprs = {
        "group_n": 128,
        "group_k": 128,
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "top_k": 1 if fuse_topk_reduce else 8,
        "compute_type": tl.bfloat16,
        "MUL_ROUTED_WEIGHT": fuse_topk_reduce,
        "FUSE_TOPK_REDUCE": fuse_topk_reduce,
        "REDUCE_TOPK": 8 if fuse_topk_reduce else 1,
    }
    _compile(_fused_moe_bf16act_fp8w_kernel.fn, sm, pointers, constexprs)


@pytest.mark.parametrize("sm, fp8_type", SM_AND_FP8_TYPE)
def test_ple_gather_compiles(sm: int, fp8_type: str) -> None:
    pointers = {
        "weight_ptr": "i64",
        "ids_ptr": "*i32",
        "output_ptr": "*bf16",
        "weight_scale": "fp32",
    }
    constexprs = {
        "is_fp8": True,
        "fp8_native": fp8_type == "fp8e4nv",
        "apply_weight_scale": True,
        "BLOCK_D": 256,
    }
    _compile(_gather_pinned_embedding_kernel, sm, pointers, constexprs)
