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
"""The output-quantization flags an Attention module caches with cache_context_plan."""

from types import SimpleNamespace
from typing import Callable

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.models.checkpoints.model_hooks import walk_cache_state, walk_full_post_load


def _attention(cache_context_plan: bool) -> Attention:
    """An Attention module whose o_proj takes FP8 input and has no AWQ pre-quant scale yet.

    Built without __init__: only the state _get_output_quant_flags reads.
    """
    attention = Attention.__new__(Attention)
    nn.Module.__init__(attention)
    attention.attn = SimpleNamespace()
    attention.o_proj = SimpleNamespace(
        has_nvfp4=False, force_dynamic_quantization=False, pre_quant_scale=None
    )
    attention.quant_config = SimpleNamespace(
        layer_quant_mode=SimpleNamespace(
            has_any_quant=lambda exclude_kv_cache=False: True,
            has_fp4_kv_cache=lambda: False,
        )
    )
    attention.has_quant_scale = True
    attention.attn_output_gate = False
    attention.is_marlin_enabled = False
    attention.cache_context_plan = cache_context_plan
    attention._output_quant_flags = None
    return attention


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "reload_hook", [walk_full_post_load, walk_cache_state], ids=["post_load", "cache_state"]
)
def test_reloaded_weights_refresh_cached_output_quant_flags(
    reload_hook: Callable[[nn.Module], None],
) -> None:
    """A weight reload that gives o_proj an AWQ pre-quant scale turns output quantization off."""
    attention = _attention(cache_context_plan=True)
    assert attention._get_output_quant_flags() == (True, False)

    attention.o_proj.pre_quant_scale = torch.ones(4)
    # The flags stay cached until the weights are reloaded.
    assert attention._get_output_quant_flags() == (True, False)
    reload_hook(attention)

    assert attention._get_output_quant_flags() == (False, False)


@pytest.mark.cpu_only
def test_output_quant_flags_are_recomputed_without_cache_context_plan() -> None:
    attention = _attention(cache_context_plan=False)
    assert attention._get_output_quant_flags() == (True, False)

    attention.o_proj.pre_quant_scale = torch.ones(4)

    assert attention._get_output_quant_flags() == (False, False)
