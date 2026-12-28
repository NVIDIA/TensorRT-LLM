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

from dataclasses import dataclass, replace

import pytest

from tensorrt_llm._torch.attention.backends import (
    AttentionLayerConfig,
    AttentionLayerConfigExtension,
)
from tensorrt_llm._torch.attention.backends.interface import MLAParams

pytestmark = pytest.mark.cpu_only


@dataclass(frozen=True)
class _Tuning(AttentionLayerConfigExtension):
    block_size: int


def test_layer_config_composes_mla_and_custom_settings():
    dense = AttentionLayerConfig(layer_idx=3, num_heads=8, num_kv_heads=2, head_dim=24)
    assert dense.mla_params is None
    assert not dense.is_mla_enable
    assert dense.out_head_size(False) == dense.out_head_size(True) == 24
    assert dense.kv_lora_rank is None
    assert dense.predicted_tokens_per_seq == 1

    mla = MLAParams(kv_lora_rank=32, qk_rope_head_dim=8, v_head_dim=12, predicted_tokens_per_seq=3)
    tuning = _Tuning(block_size=16)
    layer = replace(dense, mla_params=mla, extensions=(tuning,))
    assert layer.is_mla_enable
    assert layer.mla_params is mla
    assert layer.get_extension(_Tuning) is tuning
    assert layer.predicted_tokens_per_seq == 3
    assert layer.out_head_size(False) == 12
    assert layer.out_head_size(True) == 32
    assert replace(layer, mla_params=replace(mla, rope_append=False)).out_head_size(True) == 40
    assert not dense.has_extension(_Tuning)
    with pytest.raises(KeyError):
        dense.get_extension(_Tuning)


def test_layer_config_rejects_duplicate_extensions():
    with pytest.raises(ValueError, match="Duplicate layer extension"):
        AttentionLayerConfig(
            layer_idx=0,
            num_heads=1,
            num_kv_heads=1,
            head_dim=8,
            extensions=(_Tuning(8), _Tuning(16)),
        )


def test_extension_fields_have_one_owner():
    @dataclass
    class _Buffer(AttentionLayerConfigExtension):
        block_size: int = 8

    @dataclass
    class _Geometry(AttentionLayerConfigExtension):
        head_dim: int = 32

    buffer = _Buffer()
    config = AttentionLayerConfig(
        layer_idx=0, num_heads=1, num_kv_heads=1, head_dim=8, extensions=(buffer,)
    )
    config.block_size = 16
    assert buffer.block_size == 16
    buffer.block_size = 32
    assert config.block_size == 32
    with pytest.raises(ValueError, match="block_size"):
        replace(config, extensions=(buffer, _Tuning(8)))
    with pytest.raises(ValueError, match="head_dim"):
        replace(config, extensions=(_Geometry(),))
