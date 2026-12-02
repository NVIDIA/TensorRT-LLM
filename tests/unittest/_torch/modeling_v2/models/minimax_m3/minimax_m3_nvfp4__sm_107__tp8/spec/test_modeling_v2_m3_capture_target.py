# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker's capture target (the capture norm in the boundary all-reduce): the capture buffer's column block of a
captured layer with its fc_norm weight and eps; None when the step armed no capture norm (then the in-tree capture
runs). The capture epilogue of the loaded all-reduce op is checked once at load (``M3Eagle3Worker._build_handles``),
and the decode layer asks only for captured layers at its <= 8 rows."""

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling,
)

H = 64
LAYERS = (2, 30, 58)


def _setup(armed=True):
    hidden = torch.arange(8 * 3 * H, dtype=torch.float32).reshape(8, 3 * H).to(torch.bfloat16)
    weights = torch.randn(3, H).to(torch.bfloat16)
    meta = SimpleNamespace(hidden_states=hidden, hidden_size=H, layers_to_capture=LAYERS)
    worker = SimpleNamespace(_m3_capture_norm=(weights, 1e-5) if armed else None)
    return worker, meta, hidden, weights


def _target(worker, meta, layer_id, num_tokens):
    return modeling.M3Eagle3Worker.capture_target(worker, meta, layer_id, num_tokens)


def test_column_block_of_each_captured_layer() -> None:
    worker, meta, hidden, weights = _setup()
    for i, layer_id in enumerate(LAYERS):
        out, w, eps = _target(worker, meta, layer_id, 4)
        assert out.shape == (4, H)
        assert out.data_ptr() == hidden[:4, i * H : (i + 1) * H].data_ptr()
        assert out.stride() == hidden.stride()
        assert torch.equal(w, weights[i])
        assert eps == 1e-5


def test_none_when_the_step_armed_no_capture_norm() -> None:
    """A step that is not a fused one: the boundary all-reduce does not write the capture."""
    worker, meta, _, _ = _setup(armed=False)
    assert _target(worker, meta, LAYERS[0], 4) is None
