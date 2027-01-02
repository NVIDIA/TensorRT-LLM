# Copyright (c) 2026 SandAI. All Rights Reserved.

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

"""FP32 building blocks shared by the MAGI-2 sublayers."""

import torch

# Every SwiGLU of the model uses these activation constants.
SWIGLU_ALPHA, SWIGLU_BETA, SWIGLU_LIMIT = 1.702, 1.0, 7.0


def rms_norm(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """RMSNorm over the last dimension, returned in FP32."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * scale


def biased_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU with a bias on the linear half, over packed [gate | up] rows."""
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate = gate.clamp(max=SWIGLU_LIMIT)
    up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) + SWIGLU_BETA
    return (gate * torch.sigmoid(SWIGLU_ALPHA * gate) * up).to(gate_up.dtype)
