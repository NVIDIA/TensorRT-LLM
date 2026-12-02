# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.mapping import Mapping


def _run_variable_window_attention(
    head_dim: int,
    bounds_device: torch.device,
    *,
    include_starts: bool = True,
    include_ends: bool = True,
    attention_input_type: AttentionInputType = AttentionInputType.context_only,
) -> None:
    num_heads = 2
    num_kv_heads = 1
    num_tokens = 4
    with torch.cuda.device(0):
        attention = create_attention(
            "TRTLLM",
            layer_idx=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        metadata = attention.Metadata(
            max_num_requests=1,
            max_num_tokens=num_tokens,
            kv_cache_manager=None,
            mapping=None,
            runtime_features=None,
        )
        metadata.seq_lens = torch.tensor([num_tokens], dtype=torch.int32)
        metadata.num_contexts = 1
        metadata.request_ids = torch.tensor([0], dtype=torch.int32)
        metadata.max_seq_len = num_tokens
        metadata.prepare()

        qkv = torch.zeros(
            num_tokens,
            (num_heads + 2 * num_kv_heads) * head_dim,
            dtype=torch.bfloat16,
            device="cuda:0",
        )
        starts = torch.zeros(num_tokens, dtype=torch.int32, device=bounds_device)
        ends = torch.arange(num_tokens, dtype=torch.int32, device=bounds_device)
        forward_args = AttentionForwardArgs(
            attention_input_type=attention_input_type,
            variable_window_token_starts=starts if include_starts else None,
            variable_window_token_ends=ends if include_ends else None,
        )
        attention.forward(qkv, None, None, metadata, forward_args=forward_args)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="requires SM100 or SM103")
def test_variable_window_bounds_must_match_query_device():
    with pytest.raises(RuntimeError, match="must be on the same device as qkv_or_q"):
        _run_variable_window_attention(head_dim=128, bounds_device=torch.device("cuda:1"))


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="requires SM100 or SM103")
def test_variable_window_rejects_unsupported_kernel_configuration():
    with pytest.raises(RuntimeError, match="No TRT-LLM attention FMHA library supports"):
        _run_variable_window_attention(head_dim=64, bounds_device=torch.device("cuda:0"))


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="requires SM100 or SM103")
def test_variable_window_probe_rejects_invalid_head_size():
    assert not torch.ops.trtllm.attention_supports_variable_window(
        torch.bfloat16,
        torch.bfloat16,
        2,
        1,
        7,
        None,
        0,
        1,
        4,
        4,
        None,
        False,
        False,
        True,
        True,
    )


@pytest.mark.parametrize(
    ("include_starts", "include_ends"),
    [(True, False), (False, True)],
    ids=["starts-only", "ends-only"],
)
def test_variable_window_bounds_must_be_paired(include_starts, include_ends):
    with pytest.raises(
        ValueError,
        match="variable_window_token_starts and variable_window_token_ends must be provided together",
    ):
        _run_variable_window_attention(
            head_dim=128,
            bounds_device=torch.device("cuda:0"),
            include_starts=include_starts,
            include_ends=include_ends,
        )


def test_variable_window_bounds_reject_generation_only_attention():
    with pytest.raises(
        ValueError,
        match="variable-window bounds are supported only for context attention",
    ):
        _run_variable_window_attention(
            head_dim=128,
            bounds_device=torch.device("cuda:0"),
            attention_input_type=AttentionInputType.generation_only,
        )


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="requires SM100 or SM103")
def test_variable_window_attention_matches_dense_reference():
    num_tokens = 7
    num_heads = 2
    head_dim = 128
    attention = create_attention(
        "TRTLLM", layer_idx=0, num_heads=num_heads, num_kv_heads=1, head_dim=head_dim
    )
    metadata = attention.Metadata(
        max_num_requests=1,
        max_num_tokens=num_tokens,
        kv_cache_manager=None,
        mapping=None,
        runtime_features=None,
    )
    metadata.seq_lens = torch.tensor([num_tokens], dtype=torch.int32)
    metadata.num_contexts = 1
    metadata.request_ids = torch.tensor([0], dtype=torch.int32)
    metadata.max_seq_len = num_tokens
    metadata.prepare()

    torch.manual_seed(7)
    qkv = (
        torch.randn(
            num_tokens,
            (num_heads + 2) * head_dim,
            dtype=torch.bfloat16,
            device="cuda:0",
        )
        * 0.2
    )
    starts = torch.tensor([0, 0, 0, 0, 2, 4, 4], dtype=torch.int32, device="cuda:0")
    ends = torch.tensor([0, 3, 3, 3, 4, 6, 6], dtype=torch.int32, device="cuda:0")
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only,
        variable_window_token_starts=starts,
        variable_window_token_ends=ends,
    )
    actual = attention.forward(qkv, None, None, metadata, forward_args=forward_args)

    q, k, v = qkv.split((num_heads * head_dim, head_dim, head_dim), dim=-1)
    q = q.reshape(num_tokens, num_heads, head_dim).transpose(0, 1).unsqueeze(0)
    k = k.reshape(num_tokens, 1, head_dim).transpose(0, 1).expand(1, num_heads, -1, -1)
    v = v.reshape(num_tokens, 1, head_dim).transpose(0, 1).expand(1, num_heads, -1, -1)
    kv_positions = torch.arange(num_tokens, device="cuda:0")
    dense_mask = (kv_positions >= starts[:, None]) & (kv_positions <= ends[:, None])
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask[None, None])
    expected = expected.squeeze(0).transpose(0, 1).reshape(num_tokens, num_heads * head_dim)
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)


def test_trtllm_variable_window_paged_context_and_mixed_matches_dense_reference():
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures

    num_heads = 4
    num_kv_heads = 2
    head_dim = 128
    tokens_per_block = 32
    ctx_tokens = 7
    ctx_prefix_tokens = 3
    ctx_chunk_tokens = 4
    decode_prefix_tokens = 4
    dtype = torch.bfloat16
    device = torch.device("cuda:0")

    kv_cache_manager = KVCacheManager(
        KvCacheConfig(max_tokens=12 * tokens_per_block, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=8 * tokens_per_block,
        max_batch_size=4,
        mapping=Mapping(),
        dtype=DataType.BF16,
    )
    try:
        attention = create_attention(
            "TRTLLM",
            layer_idx=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
        )
        kv_cache_manager.add_dummy_requests(
            [1, 2, 3, 4],
            [
                decode_prefix_tokens + 1,
                ctx_tokens,
                ctx_tokens,
                ctx_prefix_tokens + ctx_chunk_tokens,
            ],
        )

        with torch.random.fork_rng(devices=[device]):
            torch.default_generator.manual_seed(11)
            torch.cuda.manual_seed(11)
            qkv_prefill = (
                torch.randn(
                    decode_prefix_tokens,
                    (num_heads + 2 * num_kv_heads) * head_dim,
                    dtype=dtype,
                    device=device,
                )
                * 0.2
            )
            qkv_ctx = (
                torch.randn(
                    ctx_tokens,
                    (num_heads + 2 * num_kv_heads) * head_dim,
                    dtype=dtype,
                    device=device,
                )
                * 0.2
            )
            qkv_decode = (
                torch.randn(
                    1,
                    (num_heads + 2 * num_kv_heads) * head_dim,
                    dtype=dtype,
                    device=device,
                )
                * 0.2
            )
            qkv_ctx_prefix = (
                torch.randn(
                    ctx_prefix_tokens,
                    (num_heads + 2 * num_kv_heads) * head_dim,
                    dtype=dtype,
                    device=device,
                )
                * 0.2
            )
            qkv_ctx_chunk = (
                torch.randn(
                    ctx_chunk_tokens,
                    (num_heads + 2 * num_kv_heads) * head_dim,
                    dtype=dtype,
                    device=device,
                )
                * 0.2
            )

        # Prefill request 1 (causal) so it can decode in the mixed batch.
        meta_prefill = attention.Metadata(
            seq_lens=torch.tensor([decode_prefix_tokens], dtype=torch.int32),
            num_contexts=1,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            kv_cache_manager=kv_cache_manager,
            request_ids=[1],
            prompt_lens=[decode_prefix_tokens],
            max_num_requests=3,
            max_num_tokens=64,
        )
        meta_prefill.prepare()
        attention.forward(qkv_prefill, None, None, meta_prefill)

        starts = torch.tensor([0, 0, 0, 0, 2, 4, 4], dtype=torch.int32, device=device)
        ends = torch.tensor([0, 3, 3, 3, 4, 6, 6], dtype=torch.int32, device=device)

        # 1. Context-only variable-window forward with paged KV cache.
        meta_ctx = attention.Metadata(
            seq_lens=torch.tensor([ctx_tokens], dtype=torch.int32),
            num_contexts=1,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            kv_cache_manager=kv_cache_manager,
            request_ids=[2],
            prompt_lens=[ctx_tokens],
            max_num_requests=3,
            max_num_tokens=64,
        )
        meta_ctx.prepare()
        assert attention.supports_variable_window(meta_ctx)
        actual_ctx = attention.forward(
            qkv_ctx.clone(),
            None,
            None,
            meta_ctx,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                variable_window_token_starts=starts,
                variable_window_token_ends=ends,
            ),
        )

        # 2. Mixed batch: variable-window context (req 3) + causal decode (req 1).
        meta_mixed = attention.Metadata(
            seq_lens=torch.tensor([ctx_tokens, 1], dtype=torch.int32),
            num_contexts=1,
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[0, decode_prefix_tokens]
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=[3, 1],
            prompt_lens=[ctx_tokens, decode_prefix_tokens],
            max_num_requests=3,
            max_num_tokens=64,
        )
        meta_mixed.prepare()
        assert attention.supports_variable_window(meta_mixed)
        mixed_qkv = torch.cat([qkv_ctx, qkv_decode], dim=0)
        actual_mixed = attention.forward(
            mixed_qkv.clone(),
            None,
            None,
            meta_mixed,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.mixed,
                variable_window_token_starts=starts,
                variable_window_token_ends=ends,
            ),
        )

        # 2b. Cached-prefix variable-window context chunk (req 4): use a fresh
        #     attention instance with chunked_prefill=True invariant across both
        #     the 3-token prefix prefill and the 4-token variable-window chunk
        #     whose bounds span saved prefix KV rows (0..2) and current chunk
        #     KV rows (3..6).
        chunk_attention = create_attention(
            "TRTLLM",
            layer_idx=0,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
        )
        chunk_features = AttentionRuntimeFeatures(chunked_prefill=True)
        meta_ctx_prefix = chunk_attention.Metadata(
            seq_lens=torch.tensor([ctx_prefix_tokens], dtype=torch.int32),
            num_contexts=1,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            kv_cache_manager=kv_cache_manager,
            request_ids=[4],
            prompt_lens=[ctx_prefix_tokens],
            max_num_requests=4,
            max_num_tokens=64,
            runtime_features=chunk_features,
        )
        meta_ctx_prefix.prepare()
        chunk_attention.forward(qkv_ctx_prefix, None, None, meta_ctx_prefix)

        chunk_starts = torch.tensor([0, 1, 1, 4], dtype=torch.int32, device=device)
        chunk_ends = torch.tensor([2, 5, 5, 6], dtype=torch.int32, device=device)
        meta_ctx_chunk = chunk_attention.Metadata(
            seq_lens=torch.tensor([ctx_chunk_tokens], dtype=torch.int32),
            num_contexts=1,
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[ctx_prefix_tokens]
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=[4],
            prompt_lens=[ctx_chunk_tokens],
            max_num_requests=4,
            max_num_tokens=64,
            runtime_features=chunk_features,
        )
        meta_ctx_chunk.prepare()
        assert chunk_attention.supports_variable_window(meta_ctx_chunk)
        actual_ctx_chunk = chunk_attention.forward(
            qkv_ctx_chunk.clone(),
            None,
            None,
            meta_ctx_chunk,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                variable_window_token_starts=chunk_starts,
                variable_window_token_ends=chunk_ends,
            ),
        )

        # 3. Generation-only metadata must report supports_variable_window() == False
        #    and reject variable-window bounds even under default attention_input_type=mixed.
        meta_gen = attention.Metadata(
            seq_lens=torch.tensor([1], dtype=torch.int32),
            num_contexts=0,
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[decode_prefix_tokens]
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=[1],
            prompt_lens=[decode_prefix_tokens],
            max_num_requests=3,
            max_num_tokens=64,
        )
        meta_gen.prepare()
        assert not attention.supports_variable_window(meta_gen)
        with pytest.raises(
            ValueError,
            match="variable-window bounds are supported only for context attention",
        ):
            attention.forward(
                qkv_decode.clone(),
                None,
                None,
                meta_gen,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.mixed,
                    variable_window_token_starts=starts[:1],
                    variable_window_token_ends=ends[:1],
                ),
            )
        with pytest.raises(
            ValueError,
            match="custom attention masks are supported only for context attention",
        ):
            attention.forward(
                qkv_decode.clone(),
                None,
                None,
                meta_gen,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.mixed,
                    attention_mask=CustomAttentionMask.CUSTOM,
                    attention_mask_data=torch.ones((1, 1), dtype=torch.bool, device="cuda"),
                ),
            )
        with pytest.raises(
            ValueError,
            match="custom attention masks are supported only for context attention",
        ):
            attention.forward(
                qkv_decode.clone(),
                None,
                None,
                meta_gen,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.mixed,
                    attention_mask=PredefinedAttentionMask.CAUSAL,
                    attention_mask_data=torch.zeros((1, 1), dtype=torch.bool, device="cuda"),
                ),
            )
        with pytest.raises(
            ValueError,
            match="CustomAttentionMask.CUSTOM requires attention_mask_data",
        ):
            attention.forward(
                qkv_ctx.clone(),
                None,
                None,
                meta_ctx,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.context_only,
                    attention_mask=CustomAttentionMask.CUSTOM,
                ),
            )
        with pytest.raises(
            ValueError,
            match="CustomAttentionMask.CUSTOM requires attention_mask_data",
        ):
            attention.forward(
                qkv_ctx.clone(),
                None,
                None,
                meta_ctx,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.context_only,
                    attention_mask=CustomAttentionMask.CUSTOM,
                    variable_window_token_starts=starts,
                    variable_window_token_ends=ends,
                ),
            )
        with pytest.raises(
            ValueError,
            match="attention_mask_data requires CustomAttentionMask.CUSTOM",
        ):
            attention.forward(
                qkv_ctx.clone(),
                None,
                None,
                meta_ctx,
                forward_args=AttentionForwardArgs(
                    attention_input_type=AttentionInputType.context_only,
                    attention_mask=PredefinedAttentionMask.CAUSAL,
                    attention_mask_data=torch.ones(
                        (ctx_tokens, ctx_tokens), dtype=torch.bool, device="cuda"
                    ),
                ),
            )

        # Dense SDPA reference for context and decode rows.
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        group = num_heads // num_kv_heads

        def _sdpa_ref(qkv_q, qkv_kv, mask):
            q = qkv_q[:, :q_dim].reshape(-1, num_heads, head_dim).transpose(0, 1).unsqueeze(0)
            k = (
                qkv_kv[:, q_dim : q_dim + kv_dim]
                .reshape(-1, num_kv_heads, head_dim)
                .repeat_interleave(group, dim=1)
                .transpose(0, 1)
                .unsqueeze(0)
            )
            v = (
                qkv_kv[:, q_dim + kv_dim :]
                .reshape(-1, num_kv_heads, head_dim)
                .repeat_interleave(group, dim=1)
                .transpose(0, 1)
                .unsqueeze(0)
            )
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return out.squeeze(0).transpose(0, 1).reshape(-1, q_dim)

        kv_pos = torch.arange(ctx_tokens, device=device)
        dense_ctx_mask = (kv_pos >= starts[:, None]) & (kv_pos <= ends[:, None])
        expected_ctx = _sdpa_ref(qkv_ctx, qkv_ctx, dense_ctx_mask[None, None])
        kv_chunk_pos = torch.arange(ctx_prefix_tokens + ctx_chunk_tokens, device=device)
        dense_chunk_mask = (kv_chunk_pos >= chunk_starts[:, None]) & (
            kv_chunk_pos <= chunk_ends[:, None]
        )
        expected_ctx_chunk = _sdpa_ref(
            qkv_ctx_chunk,
            torch.cat([qkv_ctx_prefix, qkv_ctx_chunk], dim=0),
            dense_chunk_mask[None, None],
        )
        expected_gen = _sdpa_ref(qkv_decode, torch.cat([qkv_prefill, qkv_decode], dim=0), None)

        torch.testing.assert_close(actual_ctx, expected_ctx, atol=0.05, rtol=0.02)
        torch.testing.assert_close(actual_mixed[:ctx_tokens], expected_ctx, atol=0.05, rtol=0.02)
        torch.testing.assert_close(actual_mixed[ctx_tokens:], expected_gen, atol=0.05, rtol=0.02)
        torch.testing.assert_close(actual_ctx_chunk, expected_ctx_chunk, atol=0.05, rtol=0.02)
    finally:
        kv_cache_manager.shutdown()


def _make_long_image_key_visibility_inputs(
    *,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    seq_len: int = 8,
    dtype: torch.dtype = torch.bfloat16,
):
    """Build uniform Q/K with a sharp value marker on key 1 channel 0."""
    device = torch.device("cuda:0")
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    qkv = torch.zeros(seq_len, q_dim + 2 * kv_dim, dtype=dtype, device=device)
    qkv[:, :q_dim] = 0.1
    qkv[:, q_dim : q_dim + kv_dim] = 0.1
    v_view = qkv[:, q_dim + kv_dim :].view(seq_len, num_kv_heads, head_dim)
    v_view[1, :, 0] = 10.0

    group = num_heads // num_kv_heads

    def _sdpa(mask_2d):
        q = qkv[:, :q_dim].reshape(-1, num_heads, head_dim).transpose(0, 1).unsqueeze(0)
        k = (
            qkv[:, q_dim : q_dim + kv_dim]
            .reshape(-1, num_kv_heads, head_dim)
            .repeat_interleave(group, dim=1)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        v = (
            qkv[:, q_dim + kv_dim :]
            .reshape(-1, num_kv_heads, head_dim)
            .repeat_interleave(group, dim=1)
            .transpose(0, 1)
            .unsqueeze(0)
        )
        return (
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask_2d[None, None])
            .squeeze(0)
            .transpose(0, 1)
            .reshape(-1, q_dim)
        )

    image_token_mask = torch.tensor(
        [False, True, True, True, True, True, True, False],
        dtype=torch.bool,
        device=device,
    )
    return device, qkv, image_token_mask, _sdpa


def test_trtllm_gemma3_sliding_layer_long_image_key_visibility():
    """Gemma3 sliding layer (W=4, image [1..6]): dense and compact TRTLLM
    backends both preserve full bidirectional visibility of key 1 at query 5
    and exclude key 1 at text query 7."""
    from transformers import Gemma3TextConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_gemma3 import (
        Gemma3Attention,
        build_gemma_attention_mask,
        build_gemma_context_variable_window,
    )

    num_heads, num_kv_heads, head_dim = 4, 2, 128
    tokens_per_block, sliding_window, seq_len = 32, 4, 8
    dtype = torch.bfloat16
    device, qkv, image_token_mask, _sdpa = _make_long_image_key_visibility_inputs(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        dtype=dtype,
    )

    gemma_cfg = Gemma3TextConfig(
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        query_pre_attn_scalar=head_dim,
        max_position_embeddings=256,
        torch_dtype=dtype,
    )
    model_cfg = ModelConfig(pretrained_config=gemma_cfg, attn_backend="TRTLLM")
    sliding_layer = Gemma3Attention(model_cfg, layer_idx=0, is_sliding=True).to(device)

    dense_local_mask = build_gemma_attention_mask(image_token_mask, [seq_len], [0], sliding_window)
    local_starts, ends = build_gemma_context_variable_window(
        image_token_mask.to(torch.int32), sliding_window
    )
    assert int(local_starts[5].item()) == 1
    assert int(ends[5].item()) == 6

    kv_mgr = KVCacheManager(
        KvCacheConfig(max_tokens=8 * tokens_per_block, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=8 * tokens_per_block,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.BF16,
    )
    try:
        kv_mgr.add_dummy_requests([1, 2], [seq_len, seq_len])

        def _meta(req_id):
            m = sliding_layer.attn.Metadata(
                seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                num_contexts=1,
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
                kv_cache_manager=kv_mgr,
                request_ids=[req_id],
                prompt_lens=[seq_len],
                max_num_requests=2,
                max_num_tokens=64,
            )
            m.prepare()
            return m

        sliding_dense_out = sliding_layer.attn.forward(
            qkv.clone(),
            None,
            None,
            _meta(1),
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                attention_mask=CustomAttentionMask.CUSTOM,
                attention_mask_data=dense_local_mask,
                attention_window_size=sliding_window,
            ),
        )
        meta_compact = _meta(2)
        assert sliding_layer.attn.supports_variable_window(meta_compact)
        sliding_compact_out = sliding_layer.attn.forward(
            qkv.clone(),
            None,
            None,
            meta_compact,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                attention_window_size=sliding_window,
                variable_window_token_starts=local_starts,
                variable_window_token_ends=ends,
            ),
        )
        kv_pos = torch.arange(seq_len, device=device)
        expected_out = _sdpa((kv_pos >= local_starts[:, None]) & (kv_pos <= ends[:, None]))
        assert float(sliding_dense_out[5, 0].item()) > 1.0
        assert float(sliding_compact_out[5, 0].item()) > 1.0
        assert abs(float(sliding_dense_out[7, 0].item())) < 1e-2
        assert abs(float(sliding_compact_out[7, 0].item())) < 1e-2
        torch.testing.assert_close(sliding_dense_out, expected_out, atol=0.05, rtol=0.02)
        torch.testing.assert_close(sliding_compact_out, expected_out, atol=0.05, rtol=0.02)
        torch.testing.assert_close(sliding_dense_out, sliding_compact_out, atol=0.05, rtol=0.02)
    finally:
        kv_mgr.shutdown()


def test_trtllm_gemma3_capped_global_layer_long_image_key_visibility():
    """Gemma3 global layer capped at W=3 (image [1..6]): dense and compact
    TRTLLM backends both enforce left bound q - W + 1 = 3 for query 5 (key 1
    excluded even inside the image)."""
    from transformers import Gemma3TextConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_gemma3 import (
        Gemma3Attention,
        build_gemma_attention_mask,
        build_gemma_context_variable_window,
    )

    num_heads, num_kv_heads, head_dim = 4, 2, 128
    tokens_per_block, sliding_window, global_cap, seq_len = 32, 4, 3, 8
    dtype = torch.bfloat16
    device, qkv, image_token_mask, _sdpa = _make_long_image_key_visibility_inputs(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        dtype=dtype,
    )

    gemma_cfg = Gemma3TextConfig(
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        query_pre_attn_scalar=head_dim,
        max_position_embeddings=256,
        torch_dtype=dtype,
    )
    model_cfg = ModelConfig(pretrained_config=gemma_cfg, attn_backend="TRTLLM")
    global_layer = Gemma3Attention(model_cfg, layer_idx=0, is_sliding=False).to(device)

    dense_global_mask = build_gemma_attention_mask(image_token_mask, [seq_len], [0], None)
    _, ends = build_gemma_context_variable_window(image_token_mask.to(torch.int32), sliding_window)
    global_capped_starts = torch.clamp(
        torch.arange(seq_len, device=device, dtype=torch.int32) - global_cap + 1, min=0
    )
    assert int(global_capped_starts[5].item()) == 3
    assert int(ends[5].item()) == 6

    capped_kv_mgr = KVCacheManager(
        KvCacheConfig(
            max_tokens=8 * tokens_per_block,
            enable_block_reuse=False,
            max_attention_window=[global_cap],
        ),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=8 * tokens_per_block,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.BF16,
    )
    try:
        capped_kv_mgr.add_dummy_requests([1, 2], [seq_len, seq_len])

        def _capped_meta(req_id):
            m = global_layer.attn.Metadata(
                seq_lens=torch.tensor([seq_len], dtype=torch.int32),
                num_contexts=1,
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
                kv_cache_manager=capped_kv_mgr,
                request_ids=[req_id],
                prompt_lens=[seq_len],
                max_num_requests=2,
                max_num_tokens=64,
            )
            m.prepare()
            return m

        global_dense_out = global_layer.attn.forward(
            qkv.clone(),
            None,
            None,
            _capped_meta(1),
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                attention_mask=CustomAttentionMask.CUSTOM,
                attention_mask_data=dense_global_mask,
                attention_window_size=None,
            ),
        )
        meta_compact = _capped_meta(2)
        assert global_layer.attn.supports_variable_window(meta_compact)
        global_compact_out = global_layer.attn.forward(
            qkv.clone(),
            None,
            None,
            meta_compact,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                attention_window_size=None,
                variable_window_token_starts=global_capped_starts,
                variable_window_token_ends=ends,
            ),
        )
        kv_pos = torch.arange(seq_len, device=device)
        expected_out = _sdpa((kv_pos >= global_capped_starts[:, None]) & (kv_pos <= ends[:, None]))
        assert float(global_dense_out[2, 0].item()) > 1.0
        assert float(global_compact_out[2, 0].item()) > 1.0
        assert abs(float(global_dense_out[5, 0].item())) < 1e-2
        assert abs(float(global_compact_out[5, 0].item())) < 1e-2
        torch.testing.assert_close(global_dense_out, expected_out, atol=0.05, rtol=0.02)
        torch.testing.assert_close(global_compact_out, expected_out, atol=0.05, rtol=0.02)
        torch.testing.assert_close(global_dense_out, global_compact_out, atol=0.05, rtol=0.02)
    finally:
        capped_kv_mgr.shutdown()


def test_trtllm_generic_dense_custom_mask_enforces_window_left():
    """Generic TRTLLM dense custom-mask callers still enforce an independently
    supplied attention_window_size (triangular mask + W=3 excludes key 1 at
    query 5)."""
    num_heads, num_kv_heads, head_dim = 4, 2, 128
    tokens_per_block, window_size, seq_len = 32, 3, 8
    dtype = torch.bfloat16
    device, qkv, _, _ = _make_long_image_key_visibility_inputs(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        dtype=dtype,
    )

    generic_attn = create_attention(
        "TRTLLM",
        layer_idx=0,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )
    kv_mgr = KVCacheManager(
        KvCacheConfig(max_tokens=4 * tokens_per_block, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=8 * tokens_per_block,
        max_batch_size=1,
        mapping=Mapping(),
        dtype=DataType.BF16,
    )
    try:
        kv_mgr.add_dummy_requests([1], [seq_len])
        meta = generic_attn.Metadata(
            seq_lens=torch.tensor([seq_len], dtype=torch.int32),
            num_contexts=1,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            kv_cache_manager=kv_mgr,
            request_ids=[1],
            prompt_lens=[seq_len],
            max_num_requests=1,
            max_num_tokens=64,
        )
        meta.prepare()
        triangular_mask = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        )
        generic_out = generic_attn.forward(
            qkv.clone(),
            None,
            None,
            meta,
            forward_args=AttentionForwardArgs(
                attention_input_type=AttentionInputType.context_only,
                attention_mask=CustomAttentionMask.CUSTOM,
                attention_mask_data=triangular_mask.reshape(-1),
                attention_window_size=window_size,
            ),
        )
        assert float(generic_out[2, 0].item()) > 1.0
        assert abs(float(generic_out[5, 0].item())) < 1e-2
    finally:
        kv_mgr.shutdown()
