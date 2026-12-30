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

"""Check packed scale storage on CPU without running the CUDA kernels."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.kernels.fused_ops.fp8_block_quant import (
    gdn_norm_fp8_block_quant,
    gemma_residual_norm_fp8_block_quant,
    sigmoid_mul_fp8_block_quant,
)

pytestmark = pytest.mark.cpu_only


def _check_layout(output: tuple[torch.Tensor, torch.Tensor], rows: int, width: int) -> None:
    quant, scales = output
    assert quant.shape == (rows, width)
    assert quant.dtype == torch.float8_e4m3fn and quant.is_contiguous()
    assert scales.shape == (rows, width // 512) and scales.dtype == torch.int32
    ld = (rows + 3) // 4 * 4
    assert scales.stride() == (1, ld)
    assert scales.untyped_storage().nbytes() == ld * (width // 512) * 4


@pytest.mark.parametrize("rows,width", [(0, 6144), (1024, 6144), (1025, 6144), (1025, 4096)])
def test_producer_fake_layouts(rows: int, width: int) -> None:
    with FakeTensorMode():
        x = torch.empty((rows, width), dtype=torch.bfloat16)
        gate = torch.empty((rows, width // 256, 256), dtype=torch.bfloat16)
        _check_layout(sigmoid_mul_fp8_block_quant(x, gate), rows, width)
        z = torch.empty_strided((rows, width // 128, 128), (16384, 128, 1), dtype=torch.bfloat16)
        norm = torch.empty((128,), dtype=torch.bfloat16)
        _check_layout(gdn_norm_fp8_block_quant(x.view(-1, 128), z, norm, 1e-6), rows, width)
        h = torch.empty((rows, 5120), dtype=torch.bfloat16)
        weight = torch.empty((5120,), dtype=torch.bfloat16)
        _check_layout(gemma_residual_norm_fp8_block_quant(h, h.clone(), weight, 1e-6), rows, 5120)


@pytest.mark.parametrize("rows", [1024, 1025])
def test_native_epilogue_fake_layout(rows: int) -> None:
    # The native fake must work before a model creates its first GatedMLP.
    with FakeTensorMode():
        x = torch.empty((rows, 5120), dtype=torch.float8_e4m3fn)
        scale = torch.empty_strided((rows, 10), (1, (rows + 3) // 4 * 4), dtype=torch.int32)
        weight = torch.empty((34816, 5120), dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty_strided((34816, 10), (1, 34816), dtype=torch.int32)
        output = torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first(
            x, scale, weight, weight_scale
        )
        _check_layout(output, rows, 17408)
