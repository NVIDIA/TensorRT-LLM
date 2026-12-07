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
"""The unfused attention library of the native attention op."""

import torch

from tensorrt_llm.bindings.internal import thop

from .native import NativeFmha
from .phased import FmhaParams
from .registry import fmha_lib


@fmha_lib("unfused")
class UnfusedFmha(NativeFmha):
    """Unfused context attention over cuBLAS GEMMs and a masked softmax."""

    op_is_supported = staticmethod(thop.unfused_is_supported)

    @torch.compiler.disable
    def run_context(self, params: FmhaParams) -> None:
        thop.unfused_run_context(params)


__all__ = ["UnfusedFmha"]
