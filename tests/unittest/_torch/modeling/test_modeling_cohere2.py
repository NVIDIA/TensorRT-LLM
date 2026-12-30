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
"""CPU-only regression tests for Cohere2 position_ids forwarding and NoPE apply_rope."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import Cohere2Config
from transformers.models.cohere2.modeling_cohere2 import (
    Cohere2RotaryEmbedding,
    apply_rotary_pos_emb,
)

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding
from tensorrt_llm._torch.models.modeling_cohere2 import Cohere2Attention, Cohere2DecoderLayer


@pytest.mark.cpu_only
def test_cohere2_sliding_rope_matches_hf() -> None:
    config = Cohere2Config(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        layer_types=["sliding_attention"],
    )
    with patch.object(Attention, "__init__", return_value=None) as init:
        Cohere2Attention(MagicMock(pretrained_config=config), layer_idx=0)
    params = init.call_args.kwargs["pos_embd_params"]
    x = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
    cos, sin = Cohere2RotaryEmbedding(config)(x, torch.tensor([[1, 3]]))
    expected, _ = apply_rotary_pos_emb(x, x, cos, sin)
    actual = RotaryEmbedding.apply_rotary_pos_emb(
        x, cos[..., ::2], sin[..., ::2], is_neox=params.is_neox
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
def test_cohere2_decoder_layer_forwards_position_ids() -> None:
    layer = Cohere2DecoderLayer.__new__(Cohere2DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.input_layernorm = lambda x: x
    layer.mlp = lambda x: torch.zeros_like(x)
    captured: dict[str, object] = {}

    def fake_attn(
        *,
        position_ids: torch.Tensor | None,
        hidden_states: torch.Tensor,
        attn_metadata: object,
        **kwargs: object,
    ) -> torch.Tensor:
        captured["position_ids"] = position_ids
        return hidden_states

    layer.self_attn = fake_attn
    pos_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    hidden = torch.ones((4, 8), dtype=torch.float32)

    out = layer.forward(pos_ids, hidden, attn_metadata=MagicMock())

    assert captured["position_ids"] is pos_ids
    assert torch.equal(out, hidden * 2)


@pytest.mark.cpu_only
def test_attention_apply_rope_skips_when_rotary_emb_is_none() -> None:
    nope_attn = SimpleNamespace(
        rope_fusion=False,
        rotary_emb=None,
        split_qkv=MagicMock(),
    )
    qkv = torch.ones((2, 12))
    pos_ids = torch.tensor([0, 1], dtype=torch.int32)

    out_q, out_k, out_v = Attention.apply_rope(nope_attn, qkv, None, None, pos_ids)

    assert out_q is qkv and out_k is None and out_v is None
    nope_attn.split_qkv.assert_not_called()
