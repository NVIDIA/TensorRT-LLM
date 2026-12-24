# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm.llmapi.llm_args import KvCacheConfig


@pytest.mark.cpu_only
def test_kda_cache_budget_charges_explicit_draft_scratch_per_request() -> None:
    model = ModelConfig(
        pretrained_config=KimiLinearConfig(
            architectures=["KimiLinearForCausalLM"],
            hidden_size=64,
            num_attention_heads=4,
            num_hidden_layers=4,
            kv_lora_rank=32,
            qk_rope_head_dim=8,
            linear_attn_config={
                "head_dim": 8,
                "num_heads": 4,
                "short_conv_kernel_size": 4,
                "kda_layers": [1, 3],
                "full_attn_layers": [2, 4],
            },
            dtype=torch.bfloat16,
        )
    )
    max_batch_size = 2
    scratch_tokens = 8
    kwargs = dict(
        max_batch_size=max_batch_size,
        max_seq_len=128,
        tokens_per_block=32,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
    )
    estimate = KimiK3HybridCacheManager.get_cache_size_per_token
    bytes_per_token, fixed_bytes = estimate(model, model.mapping, **kwargs)
    assert bytes_per_token > 0
    assert estimate(model, model.mapping, draft_scratch_tokens=scratch_tokens, **kwargs) == (
        bytes_per_token,
        fixed_bytes + max_batch_size * scratch_tokens * bytes_per_token,
    )
