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
"""CPU contract tests for GEMM weight layouts and OpWrapper layout declarations."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.bf16_lowm_linear import Bf16LowmLinear
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import CublasMm
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_scaled_mm import CublasScaledMm
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_bf16_gemm_blackwell import (
    CuteDslBf16GemmBlackwell,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_fp8_gemm_blackwell import (
    CuteDslFp8GemmBlackwell,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_nvfp4_dense_gemm_gelu_blackwell import (
    CuteDslNvfp4DenseGemmGeluBlackwell,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell import (
    CuteDslNvfp4DenseGemmSwigluBlackwell,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.flashinfer_mm_mxfp8 import FlashinferMmMxfp8
from tensorrt_llm._torch.modeling_v2.catalog.gemm.fp8_block_scale_low_m_gemm import (
    Fp8BlockScaleLowMGemm,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.fp8_prequantized_swap_ab_gemm import (
    Fp8PrequantizedSwapAbGemm,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_lowm_linear import Mxfp8LowmLinear
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_mxfp8_gemm_autotuned import (
    Mxfp8Mxfp8GemmAutotuned,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_swapab_gemm import Mxfp8SwapabGemm
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import Nvfp4Gemm
from tensorrt_llm._torch.modeling_v2.catalog.gemm.w4a16_weight_only_quant_gemm import (
    W4a16WeightOnlyQuantGemm,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import (
    GemmAlignments,
    GemmWeightLayout,
    GemmWeights,
)

pytestmark = pytest.mark.cpu_only


def test_gemm_op_weight_layouts_and_fingerprints() -> None:
    layouts: list[tuple[str, GemmWeightLayout]] = [
        ("cublas_mm", CublasMm.weight_layout()),
        ("cublas_mm_fp32_bias", CublasMm.weight_layout(bias_dtype=torch.float32)),
        ("nvfp4_gemm", Nvfp4Gemm.weight_layout()),
        ("nvfp4_gemm_bias", Nvfp4Gemm.weight_layout(bias_dtype=torch.bfloat16)),
        ("bf16_lowm_linear", Bf16LowmLinear.weight_layout()),
        ("cute_dsl_bf16_gemm_blackwell", CuteDslBf16GemmBlackwell.weight_layout()),
        ("cublas_scaled_mm", CublasScaledMm.weight_layout()),
        ("cublas_scaled_mm_bias", CublasScaledMm.weight_layout(bias_dtype=torch.bfloat16)),
        ("cute_dsl_fp8_gemm_blackwell", CuteDslFp8GemmBlackwell.weight_layout()),
        ("fp8_prequantized_swap_ab_gemm", Fp8PrequantizedSwapAbGemm.weight_layout()),
        ("fp8_block_scale_low_m_gemm", Fp8BlockScaleLowMGemm.weight_layout()),
        ("mxfp8_mxfp8_gemm_autotuned", Mxfp8Mxfp8GemmAutotuned.weight_layout()),
        ("flashinfer_mm_mxfp8", FlashinferMmMxfp8.weight_layout()),
        ("mxfp8_swapab_gemm", Mxfp8SwapabGemm.weight_layout()),
        ("mxfp8_lowm_linear_lin", Mxfp8LowmLinear.weight_layout(scale_swizzled=False)),
        ("mxfp8_lowm_linear_sw", Mxfp8LowmLinear.weight_layout(scale_swizzled=True)),
        ("mxfp8_lowm_linear_gated", Mxfp8LowmLinear.weight_layout(gated=True)),
        ("nvfp4_dense_swiglu", CuteDslNvfp4DenseGemmSwigluBlackwell.weight_layout()),
        ("nvfp4_dense_gelu", CuteDslNvfp4DenseGemmGeluBlackwell.weight_layout()),
        (
            "nvfp4_dense_gelu_bias",
            CuteDslNvfp4DenseGemmGeluBlackwell.weight_layout(bias_dtype=torch.bfloat16),
        ),
        ("w4a16_bf16", W4a16WeightOnlyQuantGemm.weight_layout(act_dtype=torch.bfloat16)),
        ("w4a16_fp16", W4a16WeightOnlyQuantGemm.weight_layout(act_dtype=torch.float16)),
    ]
    for name, layout in layouts:
        assert isinstance(layout, GemmWeightLayout), name
        assert len(layout.fingerprint()) == 16, name

    # Distinct weight orders / interleavings / alignments produce distinct fingerprints.
    bf16_a = Bf16LowmLinear.weight_layout()
    bf16_b = CuteDslBf16GemmBlackwell.weight_layout()
    assert bf16_a.fingerprint() != bf16_b.fingerprint()
    diff = bf16_a.diff_summary(bf16_b)
    assert diff != "identical" and "alignments" in diff and "64" in diff and "16" in diff

    # Bias-variant layout contracts for CublasMm and Nvfp4Gemm.
    for cls, btype in ((CublasMm, torch.float32), (Nvfp4Gemm, torch.bfloat16)):
        no_bias = cls.weight_layout()
        with_bias = cls.weight_layout(bias_dtype=btype)
        assert no_bias.bias is None and with_bias.bias is not None
        assert no_bias.fingerprint() != with_bias.fingerprint()
        bias_out = with_bias.bias.apply(torch.zeros((8,), dtype=btype))
        assert bias_out.dtype == btype

    nvfp4_swiglu = CuteDslNvfp4DenseGemmSwigluBlackwell.weight_layout()
    nvfp4_gelu = CuteDslNvfp4DenseGemmGeluBlackwell.weight_layout()
    assert nvfp4_swiglu.fingerprint() != nvfp4_gelu.fingerprint()
    assert nvfp4_swiglu.weight_order == "up_gate"
    assert nvfp4_gelu.weight_order == "row_major"

    # DeepGEMM UE8M0 GEMMs share identical single-matrix weight+scale layout contracts.
    assert (
        Fp8PrequantizedSwapAbGemm.weight_layout().fingerprint()
        == Fp8BlockScaleLowMGemm.weight_layout().fingerprint()
    )


def test_gemm_weight_layout_apply_and_meta_probes() -> None:
    # SwiGLU NVFP4 applies group-64 interleave on weight and R128c4 swizzle on scales.
    swiglu_layout = CuteDslNvfp4DenseGemmSwigluBlackwell.weight_layout()
    raw_w = torch.arange(256, dtype=torch.uint8)[:, None].expand(256, 128).contiguous()
    raw_s = torch.randint(1, 100, (256, 16), dtype=torch.uint8)
    packed_w, packed_s, packed_b = swiglu_layout.apply(raw_w, raw_s)
    assert packed_b is None
    assert packed_w.shape == (256, 128) and packed_w.dtype == torch.uint8
    assert not torch.equal(packed_w, raw_w)
    assert torch.equal(packed_w[:64], raw_w[:64]) and torch.equal(packed_w[64:128], raw_w[128:192])
    assert packed_s is not None and packed_s.shape == (256 * 16,) and packed_s.dtype == torch.uint8

    # Meta probes agree on col-major vs row-major strides without GPU memory.
    col_layout = CublasScaledMm.weight_layout()
    probe_col = col_layout.weight.apply(
        torch.empty((64, 128), dtype=col_layout.weight.input_dtype, device="meta")
    )
    assert tuple(probe_col.shape) == (128, 64) and probe_col.stride() == (1, 128)

    # GemmWeights bundle carries layout fingerprint cleanly.
    bundle = GemmWeights(
        weight=packed_w,
        weight_scale=packed_s,
        hidden_size=256,
        out_features=256,
        layout=swiglu_layout,
    )
    assert bundle.layout.fingerprint() == swiglu_layout.fingerprint()
    altered = replace(swiglu_layout, weight_order="gate_up")
    assert altered.fingerprint() != swiglu_layout.fingerprint()


def test_gemm_weight_layout_error_paths() -> None:
    with pytest.raises(TypeError):
        W4a16WeightOnlyQuantGemm.weight_layout(act_dtype=torch.float32)
    with pytest.raises(ValueError):
        GemmAlignments(n=0)
    with pytest.raises(ValueError):
        Bf16LowmLinear.weight_layout().apply(
            torch.zeros((16, 64), dtype=torch.bfloat16),
            weight_scale=torch.ones((16,), dtype=torch.float32),
        )
