# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check hybrid state declarations and handling of precision requests."""

import pytest
import torch

from tensorrt_llm._torch.configs.eka_v1 import EkaV1Config
from tensorrt_llm._torch.modeling_v2 import _router_index

pytestmark = pytest.mark.cpu_only


def _config() -> EkaV1Config:
    return EkaV1Config(
        architectures=["EkaV1ForCausalLM"],
        dtype="bfloat16",
        mamba_num_heads=64,
        mamba_head_dim=64,
        n_group=1,
    )


def test_layer_state_kinds():
    spec = _router_index.modeling_v2_recurrent_state_spec(_config())
    assert spec is not None
    assert sum(spec.recurrent_layer_mask) == 23
    assert [i for i, present in enumerate(spec.attention_layer_mask) if present] == [
        5,
        12,
        19,
        26,
        33,
        42,
    ]
    assert not any(m and a for m, a in zip(spec.recurrent_layer_mask, spec.attention_layer_mask))
    conv, state = spec.layers[0].planes
    assert conv.shape == (6144, 3)
    assert conv.local_sections(1) == (4096, 1024, 1024)
    assert state.shape == (64, 64, 128)
    assert conv.dtype == state.dtype == torch.bfloat16
    assert not spec.layers[1].planes


def test_recurrent_dtype():
    cfg = _config()
    policy = _router_index.get_recurrent_state_dtype_policy(cfg)
    assert policy is not None
    assert policy(cfg, None, False) == torch.bfloat16
    assert policy(cfg, torch.bfloat16, False) == torch.bfloat16
    with pytest.raises(ValueError):
        policy(cfg, torch.float32, False)
    with pytest.raises(ValueError):
        policy(cfg, None, True)


def test_fingerprint_invalidation_and_transfer_rejection():
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig

    cfg = _config()
    model_config = ModelConfig(pretrained_config=cfg)
    original = model_config.get_recurrent_state_spec()
    assert original is not None

    for field, updated, expected_shape in (
        ("mamba_state_dim", 64, (64, 64, 64)),
        ("mamba_num_groups", 4, (4608, 3)),
        ("conv_kernel", 5, (4608, 4)),
        ("mamba_num_heads", 32, (32, 64, 64)),
        ("mamba_head_dim", 32, (32, 32, 64)),
    ):
        setattr(cfg, field, updated)
        refreshed = model_config.get_recurrent_state_spec()
        assert refreshed is not None and refreshed != original
        planes = refreshed.layers[0].planes
        assert expected_shape in (planes[0].shape, planes[1].shape)
        original = refreshed

    with pytest.raises(ValueError, match="disaggregated cache transfer"):
        get_kv_cache_manager_cls(
            model_config,
            KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
            is_disagg=True,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
        )
