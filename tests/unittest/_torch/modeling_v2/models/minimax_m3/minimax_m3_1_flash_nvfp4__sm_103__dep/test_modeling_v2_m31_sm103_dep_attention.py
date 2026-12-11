# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 dep target's decode producer gates and MSA decode arming, CPU only."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        attention,
        limits,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only

HKV = 4


def _caches(pages=3, hkv=HKV):
    data = torch.zeros((pages, 2, hkv, 128, 64), dtype=torch.uint8)
    scale = torch.zeros((pages, 2, hkv, 128, 8), dtype=torch.uint8)
    index_k = torch.zeros((pages, 1, 128, 72), dtype=torch.uint8)
    return data, scale, index_k


@pytest.mark.parametrize(
    "rows, shape",
    [
        (1, (32, 256)),
        (limits.PRODUCER_L32_MAX_ROWS, (32, 256)),
        (limits.PRODUCER_L32_MAX_ROWS + 1, (16, 128)),
        (176, (16, 128)),
    ],
)
def test_launch_shape_splits_at_the_lane_bound(rows, shape):
    assert attention.launch_shape(rows) == shape


def test_nvfp4_pages_are_served():
    assert attention.cache_layout_decline_reason(*_caches(), HKV) is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d, s, i: (d.view(torch.int8), s, i),
        lambda d, s, i: (d, s, torch.zeros((3, 1, 128, 128), dtype=torch.uint8)),
        lambda d, s, i: (d, s[:2], i),
        lambda d, s, i: (d[:, :, :2], s, i),
        lambda d, s, i: (d.transpose(3, 4).contiguous().transpose(3, 4), s, i),
    ],
    ids=["int8_data", "fp8_width_index_k", "scale_pages", "kv_heads", "token_major"],
)
def test_other_cache_layouts_are_declined(mutate):
    assert attention.cache_layout_decline_reason(*mutate(*_caches()), HKV) is not None


def test_dense_layer_is_declined():
    attn = SimpleNamespace(is_sparse_attention_layer=False)
    assert attention.layer_decline_reason(attn) == "not a sparse attention layer"


def test_unfused_projection_is_declined():
    attn = SimpleNamespace(is_sparse_attention_layer=True, enable_fused_qkv_index_projection=False)
    assert "five-way" in attention.layer_decline_reason(attn)


def test_engagement_lines():
    assert attention.engagement(0) == "not installed"
    assert "on 57 sparse layers" in attention.engagement(57)


def test_arm_msa_decode_calls_the_shared_switches(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import (
        m31_tp2_msa_fused,
        msa_v1_decode,
        msa_v1_indexer,
    )

    calls = []
    monkeypatch.setattr(
        msa_v1_decode, "enable", lambda **kwargs: calls.append(("decode", kwargs)) or True
    )
    monkeypatch.setattr(m31_tp2_msa_fused, "enable", lambda: calls.append(("select", {})) or True)
    monkeypatch.setattr(msa_v1_indexer, "q8kv4_available", lambda: False)
    summary = attention.arm_msa_decode()
    assert calls == [("decode", {"ctas_per_sm": 2}), ("select", {})]
    assert "2 CTAs per SM: on" in summary
    assert "Q8KV4 NVFP4 decode indexer: MSA package unusable" in summary
