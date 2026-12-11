# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL kernels of the sm_103 DEP target: the decode step's fused add + RMSNorm kernels with a quantized second
output (the next MXFP8 projection's input, or the MegaMoE NVFP4 input and the router operand)."""
