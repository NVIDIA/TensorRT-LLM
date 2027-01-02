# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the int32 limit on dense masks that FlashInfer packs."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends import flashinfer, triton_prefill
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
        ([1], [2**31 - 9], True),  # The largest size that FlashInfer can round up to bytes.
        ([1], [2**31 - 8], False),  # The round-up of the size wraps.
        ([46340, 1, 1], [0, 88040, 0], True),  # The start limit has no round-up.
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


@pytest.mark.parametrize(
    "cached_len, uses_triton",
    [
        (16, False),  # FA2 packs the mask.
        (1 << 30, True),  # The mask has more than 2**31 elements.
    ],
)
def test_forward_routes_unpackable_mask_to_triton(cached_len, uses_triton) -> None:
    """Run one context with a cached prefix and one generation row."""
    context_len, num_heads, num_kv_heads, head_dim = 4, 2, 1, 16
    num_tokens = context_len + 1
    fa2_prefill, fa2_decode, triton_value = 1.0, 2.0, 3.0

    def make_wrapper(value):
        return SimpleNamespace(run=mock.Mock(side_effect=lambda q, kv, out: out.fill_(value)))

    prefill_wrapper = make_wrapper(fa2_prefill)
    decode_wrapper = make_wrapper(fa2_decode)
    kv_cache = torch.zeros(1, 2, num_kv_heads, 8, head_dim, dtype=torch.bfloat16)

    metadata = make_metadata([context_len, 1], [cached_len, 7], num_contexts=1)
    vars(metadata).update(
        num_generations=1,
        num_ctx_tokens=context_len,
        num_context_blocks=1,
        page_size=8,
        kv_layout="HND",
        kv_cache_manager=SimpleNamespace(get_buffers=lambda layer_idx, kv_layout: kv_cache),
        cached_token_lens=torch.tensor([cached_len, 7], dtype=torch.int32),
        qo_indptr=torch.tensor([0, context_len, num_tokens], dtype=torch.int32),
        batch_indices=None,
        positions=None,
        paged_kv_indptr=None,
        paged_kv_last_page_len=None,
        paged_kv_indptr_prefill=torch.tensor([0, 1], dtype=torch.int32),
        _paged_kv_indices=torch.zeros(1, dtype=torch.int32),
        _is_shared_kv_draft_view=False,
        uses_xqa_target_decode=lambda backend: False,
        swap_paged_kv_indices_for_layer=lambda layer_idx: None,
        get_paged_kv_indices_for_layer=lambda layer_idx: None,
        get_prefill_wrapper=lambda plan_params: prefill_wrapper,
        get_decode_wrapper=lambda plan_params: decode_wrapper,
        plan=lambda *args, **kwargs: FlashInferAttentionMetadata.plan(metadata, *args, **kwargs),
    )

    attn = FlashInferAttention.__new__(FlashInferAttention)
    attn.layer_idx = 0
    attn.num_heads = num_heads
    attn.num_kv_heads = num_kv_heads
    attn.head_dim = head_dim
    attn.q_scaling = None
    attn.flashinfer_backend = "fa2"
    attn.has_fp8_kv_cache = False
    attn.is_mla_enable = False

    mask = make_mask([context_len], [cached_len])
    output = torch.zeros(num_tokens, num_heads * head_dim, dtype=torch.bfloat16)
    with (
        mock.patch.object(flashinfer, "_append_paged_kv_cache"),
        mock.patch.object(
            triton_prefill,
            "triton_prefill_with_custom_mask",
            side_effect=lambda **kwargs: kwargs["output"].fill_(triton_value),
        ) as triton,
    ):
        attn.forward_impl(
            q=torch.zeros(num_tokens, num_heads * head_dim, dtype=torch.bfloat16),
            k=torch.zeros(num_tokens, num_kv_heads * head_dim, dtype=torch.bfloat16),
            v=torch.zeros(num_tokens, num_kv_heads * head_dim, dtype=torch.bfloat16),
            metadata=metadata,
            attention_mask_type=int(AttentionMaskType.custom_mask),
            output=output,
            attention_mask_data=mask,
        )

    assert triton.called is uses_triton
    assert prefill_wrapper.run.called is not uses_triton
    if uses_triton:
        assert triton.call_args.kwargs["custom_mask"] is mask
        assert triton.call_args.kwargs["prefix_lens"].tolist() == [cached_len]
        assert triton.call_args.kwargs["q"].shape[0] == context_len
    decode_wrapper.run.assert_called_once()
    assert decode_wrapper.run.call_args.args[0].shape[0] == 1
    assert (output[:context_len] == (triton_value if uses_triton else fa2_prefill)).all()
    assert (output[context_len:] == fa2_decode).all()
