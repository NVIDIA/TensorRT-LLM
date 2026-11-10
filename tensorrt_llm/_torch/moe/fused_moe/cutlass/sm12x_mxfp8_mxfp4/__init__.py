# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM12x MXFP8 x MXFP4 routed-expert decode chain: FlashInfer v0.7.2's SM12x CuTe DSL MoE ops,
adapted (first served by the DeepSeek-V4.1-Flash SM120 modeling_v2 target).

- ``mxfp8_q0_route``: route + MXFP8 q0;
- ``fc1_act_q1``: fc1 + SwiGLU + MXFP8 q1 with device-side split-K;
- ``fc12_fused``: the persistent fc1 + fc2 decode kernel.

fc2_finalize and everything else unmodified comes from the stock FlashInfer install.
Caller: ``tensorrt_llm/_torch/moe/fused_moe/cutlass/w4a8_mxfp4_mxfp8_sm12x_decode.py``.
"""
