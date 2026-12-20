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

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.custom_ops import torch_custom_ops
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MoERunner
from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4CutlassFusedMoEMethod

# CPU CI collects this file only if it contains the cpu_only marker.
pytestmark = pytest.mark.cpu_only


def _make_runner(x_dtype: torch.dtype, weight_dtype: torch.dtype) -> MoERunner:
    runner = MoERunner.__new__(MoERunner)
    runner.x_dtype = x_dtype
    runner.weight_dtype = weight_dtype
    runner.fused_moe_runner = Mock()
    runner.fused_moe_runner.get_tactic_num.side_effect = {1: 37, 2: 71}.get
    return runner


@pytest.mark.parametrize("gemm_idx, expected", [(1, 36), (2, 70)])
def test_sm107_bf16_moe_uses_last_tactic_for_fallback(
    monkeypatch: pytest.MonkeyPatch, gemm_idx: int, expected: int
) -> None:
    monkeypatch.setattr(torch_custom_ops, "get_sm_version", lambda: 107)
    runner = _make_runner(torch.bfloat16, torch.bfloat16)

    assert runner._resolve_fallback_tactic(-1, gemm_idx) == expected


@pytest.mark.parametrize(
    "sm_version,x_dtype,weight_dtype",
    [
        (100, torch.bfloat16, torch.bfloat16),
        (107, torch.float16, torch.float16),
        (107, torch.bfloat16, torch.float8_e4m3fn),
    ],
)
def test_moe_fallback_is_unchanged_outside_sm107_bf16(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
) -> None:
    monkeypatch.setattr(torch_custom_ops, "get_sm_version", lambda: sm_version)
    runner = _make_runner(x_dtype, weight_dtype)

    assert runner._resolve_fallback_tactic(-1, 1) == -1
    runner.fused_moe_runner.get_tactic_num.assert_not_called()


def test_sm107_bf16_moe_preserves_tuned_tactic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_custom_ops, "get_sm_version", lambda: 107)
    runner = _make_runner(torch.bfloat16, torch.bfloat16)

    assert runner._resolve_fallback_tactic(4, 1) == 4
    runner.fused_moe_runner.get_tactic_num.assert_not_called()


class _WeightShapeModule:
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        expand_ratio: int,
        expert_size: int,
        bias: bool,
    ) -> None:
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size
        self.intermediate_size_expand_ratio = expand_ratio
        self.expand_intermediate_size_per_partition = (
            intermediate_size * self.intermediate_size_expand_ratio
        )
        self.expert_size_per_partition = expert_size
        self.bias = bias
        # Constants for NVFP4.
        self.scaling_vector_size = 16  # Standard for NVFP4
        self.weight_vec_size = 16  # 16 fp4 values packed into int64
        self.block_scales_vec_size = 4  # 4 fp8 values packed into int32


def test_nvfp4_cutlass_get_weights_shapes_error_cases() -> None:
    """Test NVFP4CutlassFusedMoEMethod.get_weights_shapes for error cases."""
    method = NVFP4CutlassFusedMoEMethod()
    module = _WeightShapeModule(
        hidden_size=13, intermediate_size=16, expand_ratio=1, expert_size=4, bias=False
    )
    with pytest.raises(ValueError, match="hidden_size 13 must be divisible by 4"):
        method.get_weights_shapes(module, module.weight_vec_size, module.block_scales_vec_size)


@pytest.mark.parametrize(
    "hidden_size, intermediate_size, expand_ratio, expert_size, bias",
    [
        (512, 1024, 1, 32, True),
        (512, 1024, 2, 32, True),
        (256, 512, 1, 16, False),
        (256, 512, 2, 16, False),
        (128, 120, 1, 8, False),
        (128, 120, 2, 8, False),
        (128, 120, 1, 8, True),
        (128, 120, 2, 8, True),
    ],
)
def test_nvfp4_cutlass_get_weights_shapes(
    hidden_size: int, intermediate_size: int, expand_ratio: int, expert_size: int, bias: bool
) -> None:
    """Test NVFP4CutlassFusedMoEMethod.get_weights_shapes for alignment requirements."""
    module = _WeightShapeModule(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        expand_ratio=expand_ratio,
        expert_size=expert_size,
        bias=bias,
    )
    method = NVFP4CutlassFusedMoEMethod()
    NVFP4_ROW_ALIGNMENT = method.NVFP4_ROW_ALIGNMENT

    # Get weight shapes
    (
        w3_w1_weight_shape,
        w2_weight_shape,
        w3_w1_bias_shape,
        w2_bias_shape,
        w3_w1_weight_scale_shape,
        w2_weight_scale_shape,
    ) = method.get_weights_shapes(module, module.weight_vec_size, module.block_scales_vec_size)

    # Calculate expected aligned sizes
    intermediate_size_expand = intermediate_size * module.intermediate_size_expand_ratio
    intermediate_size_expand_aligned = (
        (intermediate_size_expand + NVFP4_ROW_ALIGNMENT - 1)
        // NVFP4_ROW_ALIGNMENT
        * NVFP4_ROW_ALIGNMENT
    )
    hidden_size_aligned = hidden_size

    expected_w3_w1_weight_shape = (
        expert_size,
        intermediate_size_expand_aligned,
        hidden_size_aligned // module.weight_vec_size,
    )
    assert w3_w1_weight_shape == expected_w3_w1_weight_shape, (
        f"w3_w1_weight_shape mismatch: got {w3_w1_weight_shape}, "
        f"expected {expected_w3_w1_weight_shape}"
    )

    expected_w2_weight_shape = (
        expert_size,
        hidden_size_aligned,
        intermediate_size_expand_aligned
        // module.intermediate_size_expand_ratio
        // module.weight_vec_size,
    )
    assert w2_weight_shape == expected_w2_weight_shape, (
        f"w2_weight_shape mismatch: got {w2_weight_shape}, expected {expected_w2_weight_shape}"
    )

    expected_w3_w1_weight_scale_shape = (
        expert_size,
        intermediate_size_expand_aligned,
        hidden_size_aligned // module.scaling_vector_size // module.block_scales_vec_size,
    )
    assert w3_w1_weight_scale_shape == expected_w3_w1_weight_scale_shape, (
        f"w3_w1_weight_scale_shape mismatch: got {w3_w1_weight_scale_shape}, "
        f"expected {expected_w3_w1_weight_scale_shape}"
    )

    expected_w2_weight_scale_shape = (
        expert_size,
        hidden_size_aligned,
        intermediate_size_expand_aligned
        // module.intermediate_size_expand_ratio
        // module.scaling_vector_size
        // module.block_scales_vec_size,
    )
    assert w2_weight_scale_shape == expected_w2_weight_scale_shape, (
        f"w2_weight_scale_shape mismatch: got {w2_weight_scale_shape}, "
        f"expected {expected_w2_weight_scale_shape}"
    )

    # Verify bias shapes
    if bias:
        expected_w3_w1_bias_shape = (expert_size, intermediate_size_expand_aligned)
        expected_w2_bias_shape = (expert_size, hidden_size_aligned)
        assert w3_w1_bias_shape == expected_w3_w1_bias_shape, (
            f"w3_w1_bias_shape mismatch: got {w3_w1_bias_shape}, "
            f"expected {expected_w3_w1_bias_shape}"
        )
        assert w2_bias_shape == expected_w2_bias_shape, (
            f"w2_bias_shape mismatch: got {w2_bias_shape}, expected {expected_w2_bias_shape}"
        )
    else:
        assert w3_w1_bias_shape is None, (
            f"Expected None for w3_w1_bias_shape, got {w3_w1_bias_shape}"
        )
        assert w2_bias_shape is None, f"Expected None for w2_bias_shape, got {w2_bias_shape}"

    assert intermediate_size_expand_aligned % NVFP4_ROW_ALIGNMENT == 0, (
        f"intermediate_size_expand_aligned {intermediate_size_expand_aligned} "
        f"not aligned to {NVFP4_ROW_ALIGNMENT}"
    )
