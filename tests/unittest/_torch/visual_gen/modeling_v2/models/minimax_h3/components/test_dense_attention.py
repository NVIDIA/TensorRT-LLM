# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import KeyPadding
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.dense_attention import (
    H3CudnnAttention,
    H3CuteFMHAAttention,
    H3DeCoAttention,
    H3FA4Attention,
    H3FlashInferAttention,
    H3SolAttention,
    H3VanillaAttention,
    create_h3_attention,
    h3_attention_classes,
    key_padding,
    resolve_h3_attention_cls,
    takes_token_tags,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.prims_dense_attention import (
    H3PrimsDenseAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.prims_routed_attention import (
    H3PrimsRoutedAttention,
    H3TrtllmSolAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.trtllm_context_attention import (
    H3TrtllmContextAttention,
)
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    DeCoQuantAttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("config", "expected_cls", "expected_padding", "expected_tags", "expected_heads_first"),
    [
        (AttentionConfig(backend="VANILLA"), H3VanillaAttention, KeyPadding.MASK, False, True),
        (AttentionConfig(backend="FA4"), H3FA4Attention, KeyPadding.PREFIX, False, False),
        (
            AttentionConfig(backend="FLASHINFER"),
            H3FlashInferAttention,
            KeyPadding.MASK,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="FLASHINFER",
                quant_attention_config=QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
            ),
            H3FlashInferAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (AttentionConfig(backend="CUDNN"), H3CudnnAttention, KeyPadding.NONE, False, False),
        (AttentionConfig(backend="CUTEDSL"), H3CuteFMHAAttention, KeyPadding.NONE, False, False),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            ),
            H3CuteFMHAAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig(
                backend="CUTEDSL",
                quant_attention_config=DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
            ),
            H3DeCoAttention,
            KeyPadding.PREFIX,
            True,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3SolAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig(backend="TRTLLM"),
            H3TrtllmContextAttention,
            KeyPadding.PREFIX,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
            ),
            H3TrtllmContextAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_k=True
                ),
            ),
            H3TrtllmContextAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_v=True
                ),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            ),
            H3PrimsDenseAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            ),
            H3PrimsDenseAttention,
            KeyPadding.NONE,
            False,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3TrtllmSolAttention,
            KeyPadding.PREFIX,
            False,
            False,
        ),
    ],
)
def test_h3_attention_claims_are_disjoint_and_consistent(
    config, expected_cls, expected_padding, expected_tags, expected_heads_first
):
    claimants = [cls for cls in h3_attention_classes() if cls.claims(config)]
    assert claimants == [expected_cls]
    assert resolve_h3_attention_cls(config) is expected_cls
    assert key_padding(config) is expected_padding
    assert takes_token_tags(config) is expected_tags
    assert expected_cls.heads_first is expected_heads_first


@pytest.mark.parametrize("backend", ["VANILLA", "FA4", "FLASHINFER", "CUTEDSL", "CUDNN"])
def test_h3_dense_attention_padding(backend):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Requires SM100")
    heads, seq, lengths = (56, 12, [8]) if backend == "FLASHINFER" else (2, 32, [17, 29])
    config = DiffusionModelConfig(
        attention=AttentionConfig(backend=backend),
        attention_metadata_state={},
    )
    attention = create_h3_attention(
        config, num_heads=heads, head_dim=128, layer_idx=0, module_name="attn"
    )
    generator = torch.Generator(device="cuda").manual_seed(10)
    q, k, v = [
        torch.randn(
            (len(lengths), seq, heads, 128),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        for _ in range(3)
    ]
    mask = torch.arange(seq, device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
    v.masked_fill_(~mask[:, :, None, None], 100)
    if backend in ("CUTEDSL", "CUDNN"):
        with pytest.raises(NotImplementedError, match="unpadded"):
            attention.forward(q, k, v, key_padding_mask=mask)
        mask = None
    q_hnd, k_hnd, v_hnd = (x.transpose(1, 2) for x in (q, k, v))
    expected = F.scaled_dot_product_attention(
        q_hnd.double(),
        k_hnd.double(),
        v_hnd.double(),
        attn_mask=mask[:, None, None, :] if mask is not None else None,
    )
    if backend == "VANILLA":
        actual = attention.forward(q_hnd, k_hnd, v_hnd, key_padding_mask=mask)
    else:
        actual = attention.forward(q, k, v, key_padding_mask=mask).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)
