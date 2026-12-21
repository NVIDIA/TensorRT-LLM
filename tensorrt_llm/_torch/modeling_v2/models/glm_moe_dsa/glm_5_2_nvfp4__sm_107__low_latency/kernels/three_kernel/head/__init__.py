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
"""Head of the GLM-5.2 MoE block under TP8 in one CuTe DSL kernel (Blackwell): router, top-8 and routing
weights, NVFP4 quantization of the block's input, and the shared expert's gate_up GEMM with SwiGLU, handed to the
routed-expert and tail kernels behind it by tagged words. ``prepare`` compiles it and must run before graph
capture. Importing this package imports the CuTe DSL."""

from .op import (
    H_COLS,
    MAX_TOKENS,
    SQ_STRIDE,
    TAG_BITS,
    UNITS,
    X_CODE_COLS,
    X_SF_COLS,
    grid,
    h_writers,
    kernel_attributes,
    make_handover,
    moe_head,
    partial_set_offset,
    partial_slots_shape,
    prepare,
    smem_bytes,
    stamp_layout,
    supported,
    x_writers,
)

__all__ = [
    "H_COLS",
    "MAX_TOKENS",
    "SQ_STRIDE",
    "TAG_BITS",
    "UNITS",
    "X_CODE_COLS",
    "X_SF_COLS",
    "grid",
    "h_writers",
    "make_handover",
    "moe_head",
    "kernel_attributes",
    "prepare",
    "smem_bytes",
    "stamp_layout",
    "supported",
    "x_writers",
]
