# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared gate-lower-bound resolution checks for GLM-5.3-Flash KDA adapters."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.glm5_next import Glm5NextTextConfig
from tensorrt_llm._torch.modules.kimi_kda import _kda_kernels


def assert_glm5_next_adapter_resolves_gate_lower_bound(
    adapter_cls: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify raw, resolved, overridden, and safe-gate bound resolution on one GLM adapter."""
    monkeypatch.setattr(_kda_kernels, "is_kda_optimized_supported", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_prefill_available", lambda: True)
    monkeypatch.setattr(_kda_kernels, "is_intree_mtp_available", lambda: True)

    base_linear = {"num_heads": 4, "head_dim": 128, "short_conv_kernel_size": 4}
    raw_cfg = SimpleNamespace(
        hidden_size=512, rms_norm_eps=1e-5, linear_attn_config=dict(base_linear)
    )
    resolved_cfg = Glm5NextTextConfig(
        hidden_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        linear_attn_config=dict(base_linear),
        linear_lower_bound=-3.0,
    )
    override_cfg = Glm5NextTextConfig(
        hidden_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        linear_attn_config=dict(base_linear),
    )
    override_cfg.linear_attn_config["gate_lower_bound"] = -2.0
    safe_null_cfg = SimpleNamespace(
        hidden_size=512,
        rms_norm_eps=1e-5,
        linear_attn_config={**base_linear, "gate_lower_bound": None, "safe_gate": True},
    )
    unsafe_null_cfg = SimpleNamespace(
        hidden_size=512,
        rms_norm_eps=1e-5,
        linear_attn_config={**base_linear, "gate_lower_bound": None, "safe_gate": False},
    )

    with torch.device("meta"):
        raw_layer = adapter_cls(raw_cfg, layer_idx=0)
        resolved_layer = adapter_cls(resolved_cfg, layer_idx=0)
        override_layer = adapter_cls(override_cfg, layer_idx=0)
        safe_null_layer = adapter_cls(safe_null_cfg, layer_idx=0)
        unsafe_null_layer = adapter_cls(unsafe_null_cfg, layer_idx=0)

    assert raw_layer.gate_lower_bound == -5.0
    assert raw_layer._dispatch.uses_optimized_decode
    assert raw_layer._dispatch.uses_optimized_verify
    assert resolved_layer.gate_lower_bound == -3.0
    assert override_layer.gate_lower_bound == -2.0
    assert safe_null_layer.gate_lower_bound == -5.0
    assert unsafe_null_layer.gate_lower_bound is None
    assert not unsafe_null_layer._dispatch.uses_optimized_decode
    assert not unsafe_null_layer._dispatch.uses_optimized_verify
