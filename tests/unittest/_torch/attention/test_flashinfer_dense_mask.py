# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the int32 limit on dense masks that FlashInfer packs."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.flashinfer import (
    FlashInferAttention,
    FlashInferAttentionMetadata,
)
from tensorrt_llm.functional import AttentionMaskType

pytestmark = pytest.mark.cpu_only


def make_metadata(context_lens, cached_lens=None, num_contexts=None):
    metadata = SimpleNamespace(
        num_contexts=len(context_lens) if num_contexts is None else num_contexts,
        num_generations=0,
        is_cuda_graph=False,
        seq_lens=torch.tensor(context_lens, dtype=torch.int32),
        kv_cache_manager=object(),
        kv_cache_params=SimpleNamespace(
            num_cached_tokens_per_seq=cached_lens or [0] * len(context_lens)
        ),
        _multi_item_params=None,
        _plan_with_params=lambda plan_params, backend: plan_params,
        can_pack_dense_mask=lambda mask: FlashInferAttentionMetadata.can_pack_dense_mask(
            metadata, mask
        ),
    )
    return metadata


def make_mask(context_lens, cached_lens=None) -> torch.Tensor:
    """Expand one element, so that a large mask uses no memory."""
    cached_lens = cached_lens or [0] * len(context_lens)
    num_elements = sum(q * (p + q) for q, p in zip(context_lens, cached_lens))
    return torch.ones(1, dtype=torch.bool).expand(num_elements)


@pytest.mark.parametrize(
    "context_lens, cached_lens, expected",
    [
        ([46340], None, True),
        ([46341], None, False),  # One mask is larger than int32.
        ([33000, 33000], None, True),  # Only the end offset is larger than int32.
        ([33000, 33000, 33000], None, False),  # The last start is larger than int32.
        ([4096], [1 << 20], False),  # The cached prefix counts.
    ],
)
def test_can_pack_dense_mask(context_lens, cached_lens, expected) -> None:
    metadata = make_metadata(context_lens, cached_lens)
    mask = make_mask(context_lens, cached_lens)
    assert FlashInferAttentionMetadata.can_pack_dense_mask(metadata, mask) is expected


@pytest.mark.parametrize(
    "backend, context_len, xqa_target_decode, num_kv_heads, expected",
    [
        ("fa2", 46340, False, 1, False),
        ("fa2", 46341, False, 1, True),
        ("fa2", 46341, True, 1, False),  # Triton does not support XQA rows.
        ("fa2", 46341, False, 3, False),  # Triton needs an integral head ratio.
        ("trtllm-gen", 2, False, 1, True),
    ],
)
def test_dense_mask_triton_route(
    backend, context_len, xqa_target_decode, num_kv_heads, expected
) -> None:
    attn = SimpleNamespace(
        flashinfer_backend=backend, head_dim=64, num_heads=4, num_kv_heads=num_kv_heads
    )
    metadata = make_metadata([context_len])
    route = FlashInferAttention._prefills_dense_mask_with_triton(
        attn, metadata, make_mask([context_len]), xqa_target_decode
    )
    assert route is expected


@pytest.mark.parametrize(
    "context_len, num_contexts, raises",
    [
        (46340, 1, False),
        (46341, 1, True),
        (46341, 0, False),  # Only prefill packs the mask.
    ],
)
def test_plan_rejects_unpackable_mask(context_len, num_contexts, raises) -> None:
    metadata = make_metadata([context_len], num_contexts=num_contexts)
    expectation = pytest.raises(ValueError, match="int32 offsets") if raises else nullcontext()
    with expectation:
        FlashInferAttentionMetadata.plan(
            metadata,
            num_heads=4,
            num_kv_heads=1,
            head_dim=64,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            attention_mask_type=int(AttentionMaskType.custom_mask),
            attention_mask_data=make_mask([context_len]),
        )
