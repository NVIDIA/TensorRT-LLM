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
"""
CuTe DSL attention backend family for visual generation models.

  fmha.py — CuTeDSLAttention (dense and blockscaled JIT FMHA)
  deco.py — DeCoAttention (DeCo-Attention: NVFP4 Q/K with compensation, FP8 or NVFP4 PV)
  plpa.py — PlpaAttention (PLPA attention: paired NVFP4 or rotated FP8 Q/K, FP8 PV)
"""

from .deco import DeCoAttention
from .fmha import CuTeDSLAttention, _cute_dsl_import_error
from .plpa import PlpaAttention

__all__ = [
    "CuTeDSLAttention",
    "DeCoAttention",
    "PlpaAttention",
    "_cute_dsl_import_error",
]
