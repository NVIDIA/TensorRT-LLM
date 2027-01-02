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
"""GEMM weight layout specs, builders, bundles, and verification helpers."""

from .layouts import (
    assert_gemm_weights_match_layout,
    build_bf16_gemm_weight_layout,
    build_fp8_block_2d_weight_layout,
    build_fp8_deepgemm_ue8m0_weight_layout,
    build_fp8_per_tensor_col_major_weight_layout,
    build_mxfp8_gemm_weight_layout,
    build_nvfp4_gemm_weight_layout,
    build_unscaled_col_major_gemm_weight_layout,
    build_w4a16_weight_only_gemm_weight_layout,
)
from .spec import GemmAlignments, GemmWeightLayout, GemmWeights

__all__ = [
    "GemmAlignments",
    "GemmWeightLayout",
    "GemmWeights",
    "assert_gemm_weights_match_layout",
    "build_bf16_gemm_weight_layout",
    "build_fp8_block_2d_weight_layout",
    "build_fp8_deepgemm_ue8m0_weight_layout",
    "build_fp8_per_tensor_col_major_weight_layout",
    "build_mxfp8_gemm_weight_layout",
    "build_nvfp4_gemm_weight_layout",
    "build_unscaled_col_major_gemm_weight_layout",
    "build_w4a16_weight_only_gemm_weight_layout",
]
