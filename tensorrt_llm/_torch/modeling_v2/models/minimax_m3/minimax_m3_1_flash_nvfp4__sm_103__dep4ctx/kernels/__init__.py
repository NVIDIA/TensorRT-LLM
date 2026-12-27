# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernels of the dep4ctx ModelCore: fused add + RMSNorm with quantized outputs, the MegaMoE top-k reduce, the
shared expert's SwiGLU, the prefill router GEMM and the LM head GEMM."""
