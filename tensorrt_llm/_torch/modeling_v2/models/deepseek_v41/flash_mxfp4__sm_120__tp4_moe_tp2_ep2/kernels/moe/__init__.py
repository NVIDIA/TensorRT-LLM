# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE decode kernels (1..128 rows) of this target, one file per kernel:

* ``routed_decode``: the routed experts, one persistent CuTe DSL fc1 + fc2 kernel built from FlashInfer's SM12x
  MXFP8 x MXFP4 decode chain, reading TensorRT-LLM's stored expert weights in place. It runs behind the fused router
  (``csrc/dsv4FusedRouter.cu``), which writes its route and MXFP8 q0.
* ``shared_decode``: this rank's piece of the shared expert.

Every self-resetting counter and route workspace these kernels use is allocated at load by the caller and passed
in; the layers share them because their launches are ordered on one stream.
"""
