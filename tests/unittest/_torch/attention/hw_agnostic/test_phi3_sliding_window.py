# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch, sentinel

import pytest

from tensorrt_llm._torch.models.modeling_phi3 import Attention, Phi3Attention, RopeParams

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "window, overrides, expected",
    [
        (2047, {}, 2047),
        (None, {}, None),
        (0, {}, None),
        (4096, {}, None),
        (2047, {"attention_window_size": 1024}, 1024),
        (2047, {"attention_window_size": None}, None),
    ],
)
def test_phi3_sliding_window(window, overrides, expected):
    config = SimpleNamespace(
        hidden_size=3072,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=4096,
        sliding_window=window,
        attention_bias=False,
        torch_dtype=None,
    )
    model_config = SimpleNamespace(pretrained_config=config, max_seq_len=4096)
    with (
        patch.object(RopeParams, "from_config"),
        patch.object(Attention, "__init__", return_value=None),
    ):
        attention = Phi3Attention(model_config, layer_idx=0)

    with patch.object(Attention, "forward") as forward:
        attention.forward(
            position_ids=None,
            hidden_states=object(),
            attn_metadata=object(),
            lora_params=sentinel.lora_params,
            **overrides,
        )

    assert forward.call_args.kwargs["attention_window_size"] == expected
    assert forward.call_args.kwargs["lora_params"] is sentinel.lora_params
