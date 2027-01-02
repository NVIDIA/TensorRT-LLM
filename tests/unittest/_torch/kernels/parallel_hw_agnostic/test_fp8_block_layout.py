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

"""Check the native Gate/Up fake implementation without running CUDA kernels."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import tensorrt_llm  # noqa: F401  (registers the native operator and its fake)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("rows", [1024, 1025])
def test_native_epilogue_fake_layout(rows: int) -> None:
    # The native fake must work before a model creates its first GatedMLP.
    with FakeTensorMode():
        ld = (rows + 3) // 4 * 4
        x = torch.empty((rows, 5120), dtype=torch.float8_e4m3fn)
        scale = torch.empty_strided((rows, 10), (1, ld), dtype=torch.int32)
        weight = torch.empty((34816, 5120), dtype=torch.float8_e4m3fn)
        weight_scale = torch.empty_strided((34816, 10), (1, 34816), dtype=torch.int32)
        quant, scales = torch.ops.trtllm.fp8_block_gate_up_swiglu_gate_first(
            x, scale, weight, weight_scale
        )
        width = weight.shape[0] // 2
        assert quant.shape == (rows, width)
        assert quant.dtype == torch.float8_e4m3fn and quant.is_contiguous()
        assert scales.shape == (rows, width // 512) and scales.dtype == torch.int32
        assert scales.stride() == (1, ld)
        assert scales.untyped_storage().nbytes() == ld * scales.shape[1] * scales.element_size()
