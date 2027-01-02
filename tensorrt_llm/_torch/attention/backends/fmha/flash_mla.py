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
"""The FlashMLA FMHA library of the native attention op."""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings.internal import thop

from .native import NativeFmha
from .phased import FmhaParams
from .registry import fmha_lib

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.layer_config import AttentionLayerConfig


@fmha_lib("flash_mla")
class FlashMlaFmha(NativeFmha):
    """FlashMLA generation kernels (SM90, 64-token pages, 576-wide latent heads)."""

    op_is_supported = staticmethod(thop.flash_mla_is_supported)

    @classmethod
    def _is_available(cls, attn: "AttentionLayerConfig") -> bool:
        return get_sm_version() == 90 and attn.head_dim == 576 and super()._is_available(attn)

    @torch.compiler.disable
    def run_mla_generation(self, params: FmhaParams) -> None:
        thop.flash_mla_run_generation(params)


__all__ = ["FlashMlaFmha"]
