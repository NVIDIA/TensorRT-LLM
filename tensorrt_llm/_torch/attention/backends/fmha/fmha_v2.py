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
"""The fmha_v2 FMHA library of the native attention op."""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings.internal import thop

from .native import NativeFmha
from .phased import FmhaParams

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention


class FmhaV2Fmha(NativeFmha):
    """fmha_v2 kernels: context FMHA, and MLA generation over the paged latent cache."""

    op_is_supported = staticmethod(thop.fmha_v2_is_supported)

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if is_sm_100f() and (attn.is_mla_enable or attn.head_dim not in (72, 104)):
            return False
        return super()._is_available(attn)

    @classmethod
    def serves_dense_mha_generation(cls) -> bool:
        # fmha_v2 initializes its generation runner only for MLA (phasedFmha.cpp).
        return False

    @torch.compiler.disable
    def run_context(self, params: FmhaParams) -> None:
        thop.fmha_v2_run_context(params)

    @torch.compiler.disable
    def run_generation(self, params: FmhaParams) -> None:
        thop.fmha_v2_run_generation(params)

    run_mla_context = run_context
    run_mla_generation = run_generation


__all__ = ["FmhaV2Fmha"]
