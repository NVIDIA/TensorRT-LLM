# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the w4a16_weight_only_quant_gemm catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.gemm.w4a16_weight_only_quant_gemm import (
    W4a16WeightOnlyQuantGemm,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.w4a16_weight_only_quant_gemm import (
    w4a16_weight_only_quant_gemm as op,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "w4a16_weight_only_quant_gemm requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, k, n, dtype = s["m"], s["k"], s["n"], s["dtype"]
    torch.manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    w_src = (torch.rand((k, n), dtype=dtype) * 2 - 1.0).cpu()
    unpacked_q, processed_b, b_scales = (
        torch.ops.trtllm._symmetric_quantize_last_axis_of_batched_matrix(w_src, torch.quint4x2)
    )
    w_int8 = torch.ops.trtllm.unpack_int4_packed_tensor_to_int8(unpacked_q.cpu()).cuda()
    processed_b_cuda = processed_b.cuda()
    b_scales_cuda = b_scales.cuda()
    a = torch.randn((m, k), dtype=dtype, device="cuda")

    out = op(a, processed_b_cuda, b_scales_cuda, output_dtype=dtype)
    bundle = GemmWeights(
        weight=processed_b_cuda,
        weight_scale=b_scales_cuda,
        hidden_size=k,
        out_features=n,
        layout=W4a16WeightOnlyQuantGemm.weight_layout(act_dtype=dtype),
    )
    with validating(op):
        out_b = op(a, None, None, output_dtype=dtype, weights=bundle)
    assert torch.equal(out_b, out)
    ref = op.reference(a, w_int8, b_scales_cuda, output_dtype=dtype)
    assert out.shape == (m, n) and out.dtype == dtype
    rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
    assert rel < 1e-2, f"rel err {rel:.3e}"


def test_guards_refuse_unaligned_k_and_dtype_mismatch() -> None:
    a = torch.randn((4, 128), dtype=torch.bfloat16, device="cuda")
    w = torch.zeros((64, 64), dtype=torch.int8, device="cuda")
    s = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="weight_scale dtype"):
        with validating(op):
            op(a, w, s.half())
    with pytest.raises(AssertionError, match="K % 64 == 0"):
        with validating(op):
            op(torch.randn((4, 96), dtype=torch.bfloat16, device="cuda"), w, s[:64].contiguous())

    layout = W4a16WeightOnlyQuantGemm.weight_layout(act_dtype=torch.bfloat16)
    bundle = GemmWeights(weight=w, weight_scale=s, hidden_size=64, out_features=128, layout=layout)
    with validating(op):
        op(a[:, :64].contiguous(), None, None, weights=bundle)
    bad_bundle = replace(bundle, layout=replace(layout, weight_order="row_major"))
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(a[:, :64].contiguous(), None, None, weights=bad_bundle)
