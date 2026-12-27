# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from transformers import Gemma4TextConfig

import tensorrt_llm
from tensorrt_llm._torch.models.modeling_gemma4 import _get_gemma4_kv_cache_layer_specs
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

GEMMA3_1B_CONFIG = {
    "architectures": ["Gemma3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_logit_softcapping": None,
    "bos_token_id": 2,
    "cache_implementation": "hybrid",
    "eos_token_id": [1, 106],
    "final_logit_softcapping": None,
    "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "initializer_range": 0.02,
    "intermediate_size": 6912,
    "max_position_embeddings": 32768,
    "model_type": "gemma3_text",
    "num_attention_heads": 4,
    "num_hidden_layers": 6,
    "num_key_value_heads": 1,
    "pad_token_id": 0,
    "query_pre_attn_scalar": 256,
    "rms_norm_eps": 1e-06,
    "rope_local_base_freq": 10000,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": 4,
    "sliding_window_pattern": 6,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.50.0.dev0",
    "use_cache": True,
    "vocab_size": 262144,
}

GEMMA4_SMALL_CONFIG = {
    "model_type": "gemma4_text",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 6,  # 5 sliding + 1 full
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "global_head_dim": 128,
    "num_global_key_value_heads": 1,
    "hidden_activation": "gelu_pytorch_tanh",
    "max_position_embeddings": 1024,
    "rms_norm_eps": 1e-6,
    "sliding_window": 4,
    "attention_k_eq_v": True,
    "enable_moe_block": False,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "use_double_wide_mlp": False,
    "final_logit_softcapping": 30.0,
    "rope_parameters": {
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": 10000.0,
        },
        "full_attention": {
            "rope_type": "proportional",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    },
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
}


def build_gemma4_kv_cache_manager(
    config: Gemma4TextConfig,
    *,
    num_blocks: int,
    batch_size: int,
    tokens_per_block: int = 32,
) -> KVCacheManagerV2:
    specs = _get_gemma4_kv_cache_layer_specs(config)
    head_dims = [spec.head_dim for spec in specs]
    kv_heads = [spec.num_kv_heads for spec in specs]
    uniform_head_dim = len(set(head_dims)) == 1
    uniform_kv_heads = len(set(kv_heads)) == 1
    max_seq_len = num_blocks * tokens_per_block
    windows = None
    if config.sliding_window and not (uniform_head_dim and uniform_kv_heads):
        # Distinct windows make V2 allocate separate pools for different page sizes.
        windows = [
            max_seq_len - 1 if kind == "sliding_attention" else max_seq_len
            for kind in config.layer_types
        ]
    return KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=max_seq_len, enable_block_reuse=False, max_attention_window=windows
        ),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=config.num_hidden_layers,
        num_kv_heads=kv_heads[0] if uniform_kv_heads else kv_heads,
        head_dim=head_dims[0] if uniform_head_dim else head_dims,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=batch_size,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=(
            tensorrt_llm.bindings.DataType.HALF
            if config.torch_dtype == torch.float16
            else tensorrt_llm.bindings.DataType.BF16
        ),
    )
