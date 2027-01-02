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
"""The trtllm-gen FMHA library of the native attention op."""

from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings.internal import thop

from .kv_splits import (
    KERNEL_SELECTION_SPLITS,
    KvSplitRule,
    generation_min_kv_splits,
    resolve_kv_split_rule,
)
from .native import NativeFmha
from .phased import FmhaParams
from .registry import fmha_lib

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention


@fmha_lib("trtllm_gen")
class TrtllmGenFmha(NativeFmha):
    """trtllm-gen kernels: context FMHA, GQA/MQA generation and MLA generation."""

    supports_variable_window = True
    op_is_supported = staticmethod(thop.trtllm_gen_is_supported)
    # Chooses the KV splits of the layer's generation calls; None keeps the kernel selection's.
    kv_split_rule: Optional[KvSplitRule] = None

    def __init__(self, attn: "TrtllmAttention") -> None:
        super().__init__(attn)
        self.kv_split_rule = resolve_kv_split_rule(attn)

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        return is_sm_100f() and super()._is_available(attn)

    @torch.compiler.disable
    def run_context(self, params: FmhaParams) -> None:
        thop.trtllm_gen_run_context(params)

    @torch.compiler.disable
    def run_generation(self, params: FmhaParams) -> None:
        rule = self.kv_split_rule
        if rule is not None and params.min_kv_splits == KERNEL_SELECTION_SPLITS:
            params.min_kv_splits = generation_min_kv_splits(rule, params)
        thop.trtllm_gen_run_generation(params)

    run_mla_context = run_context
    run_mla_generation = run_generation


__all__ = ["TrtllmGenFmha"]
