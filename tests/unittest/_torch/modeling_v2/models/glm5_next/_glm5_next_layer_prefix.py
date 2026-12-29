# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared checks for GLM-5.3-Flash targets building a layer prefix.

A layer-wise benchmark cuts ``num_hidden_layers`` and the per-layer lists but leaves the index
lists of ``linear_attn_config`` (``kda_layers``, ``full_attn_layers``) as the checkpoint states
them; each target's schedule check compares only the indices below ``num_hidden_layers``.
"""

import types
from typing import Callable

import pytest

# GLM-5.3-Flash: 45 layers, a sparse-attention layer every fourth (3, 7, ..., 43), dense MLP in 0-2.
LAYERS = 45
_SPARSE = tuple(range(3, LAYERS, 4))
_KDA = tuple(i for i in range(LAYERS) if i not in _SPARSE)


def text_config(
    num_layers: int, kda_layers=_KDA, full_attn_layers=_SPARSE
) -> types.SimpleNamespace:
    """The text config cut to its first ``num_layers``, the index lists left as the checkpoint has them."""
    return types.SimpleNamespace(
        model_type="glm5_next_text",
        num_hidden_layers=num_layers,
        layer_types=[
            "deepseek_sparse_attention" if i in _SPARSE else "linear_attention"
            for i in range(num_layers)
        ],
        mlp_layer_types=["dense" if i < 3 else "sparse" for i in range(num_layers)],
        first_k_dense_replace=3,
        linear_attn_config={
            "kda_layers": list(kda_layers),
            "full_attn_layers": list(full_attn_layers),
        },
    )


def assert_schedule_resolves(resolve: Callable, num_layers: int) -> None:
    config = text_config(num_layers)
    schedule = resolve(config)
    assert len(schedule.attention) == num_layers
    config.layer_types = [
        "indexed_attention" if i in _SPARSE else "linear_attention" for i in range(num_layers)
    ]
    assert resolve(config).attention == schedule.attention


def assert_disagreeing_prefix_raises(resolve: Callable) -> None:
    # Layer 2 listed as sparse attention, layer 3 as KDA: wrong within the 4 layers built.
    kda = [0, 1, 3, *(i for i in _KDA if i > 3)]
    with pytest.raises(ValueError, match="kda_layers disagrees with layer_types"):
        resolve(text_config(4, kda_layers=kda))
