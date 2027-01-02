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
"""The XQA FMHA library of the native attention op."""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings.internal import thop

from .native import NativeFmha
from .phased import FmhaParams
from .registry import fmha_lib

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.layer_config import AttentionLayerConfig


@fmha_lib("xqa")
class XqaFmha(NativeFmha):
    """XQA generation kernels; the op runs an MHA call on MMHA when XQA has no perf gain or declines it."""

    op_is_supported = staticmethod(thop.xqa_is_supported)

    @classmethod
    def _is_available(cls, attn: "AttentionLayerConfig") -> bool:
        if is_sm_100f():
            return False
        return super()._is_available(attn)

    def is_phase_supported(self, params: FmhaParams, is_gen: bool) -> bool:
        # Judge support at the longest KV history the selection cache key admits; beam search
        # stays inside the cyclic window, past which the op runs MMHA.
        metadata = params.meta
        if is_gen and metadata.max_seq_len is not None:
            beam_width = getattr(metadata, "effective_beam_width", metadata.beam_width)
            params.max_past_kv_length = (
                metadata.max_seq_len
                if beam_width == 1
                else min(metadata.max_seq_len, params.cyclic_attention_window_size - 1)
            )
        return thop.xqa_is_supported(params, is_gen)

    @torch.compiler.disable
    def run_generation(self, params: FmhaParams) -> None:
        thop.xqa_run_generation(params)

    run_mla_generation = run_generation


__all__ = ["XqaFmha"]
