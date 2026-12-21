# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import contextlib

import pytest
import torch
import transformers

import tensorrt_llm
from tensorrt_llm import mapping as mapping_lib
from tensorrt_llm._torch import metadata as metadata_lib
from tensorrt_llm._torch import model_config as model_config_lib
from tensorrt_llm._torch.attention.backends import utils as attention_utils
from tensorrt_llm._torch.models import modeling_phi3
from tensorrt_llm._torch.pyexecutor import resource_manager
from tensorrt_llm.bindings import executor as executor_lib

PHI3_TINY_CONFIG = {
    "architectures": ["Phi3ForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "original_max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-5,
    "attention_bias": False,
    "hidden_act": "silu",
    "pad_token_id": 0,
    "sliding_window": None,
    "torch_dtype": "bfloat16",
    # Wider than the 0.02 default so positional effects show up in the logits.
    "initializer_range": 0.1,
}


@contextlib.contextmanager
def kv_cache_manager_context(kv_cache_manager):
    try:
        yield
    finally:
        kv_cache_manager.shutdown()


@pytest.mark.parametrize("backend", ["VANILLA", "TRTLLM"])
@torch.no_grad()
def test_phi3_allclose_to_hf(backend):
    """Unfused RoPE (VANILLA) needs the decoder to forward position_ids to attention."""
    metadata_cls = attention_utils.get_attention_backend(backend).Metadata

    torch.random.manual_seed(0)
    config = transformers.Phi3Config.from_dict(PHI3_TINY_CONFIG)
    dtype = config.torch_dtype
    device = torch.device("cuda")

    hf_phi3 = transformers.Phi3ForCausalLM(config).eval().to(device)
    hf_phi3.init_weights()
    hf_phi3 = hf_phi3.to(dtype)

    model_config = model_config_lib.ModelConfig(pretrained_config=config, attn_backend=backend)
    phi3 = modeling_phi3.Phi3ForCausalLM(model_config).to(dtype).to(device)
    phi3.load_weights(hf_phi3.state_dict())

    num_blocks = 1
    tokens_per_block = 128
    head_dim = config.hidden_size // config.num_attention_heads
    max_seq_len = num_blocks * tokens_per_block
    mapping = mapping_lib.Mapping(world_size=1, tp_size=1, rank=0)
    kv_cache_manager = resource_manager.KVCacheManager(
        executor_lib.KvCacheConfig(max_tokens=num_blocks * tokens_per_block),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=1,
        mapping=mapping,
        dtype=tensorrt_llm.bindings.DataType.BF16,
    )

    with kv_cache_manager_context(kv_cache_manager):
        input_ids = torch.tensor(
            [100, 200, 300, 100, 200, 100, 400, 500], dtype=torch.int, device=device
        )
        request_ids = [1]
        prompt_lens = [input_ids.size(-1)]
        kv_cache_manager.add_dummy_requests(request_ids, prompt_lens)

        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([input_ids.size(-1)], dtype=torch.int),
            num_contexts=1,
            kv_cache_params=metadata_lib.KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[0]
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
        )
        position_ids = torch.arange(input_ids.size(-1), device=device).unsqueeze(0)
        attn_metadata.prepare()
        logits = phi3.forward(
            input_ids=input_ids, position_ids=position_ids, attn_metadata=attn_metadata
        )
        ref = hf_phi3.forward(
            input_ids=input_ids.unsqueeze(0), position_ids=position_ids, use_cache=True
        )
        torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.1, rtol=0.1)

        gen_input_ids = torch.tensor([600], dtype=torch.int, device=device)
        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([1], dtype=torch.int),
            num_contexts=0,
            kv_cache_params=metadata_lib.KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[input_ids.size(-1)]
            ),
            max_num_requests=1,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
        )
        gen_position_ids = torch.tensor([[input_ids.size(-1)]], device=device)
        attn_metadata.prepare()
        logits = phi3.forward(
            input_ids=gen_input_ids, position_ids=gen_position_ids, attn_metadata=attn_metadata
        )
        ref = hf_phi3.forward(
            input_ids=gen_input_ids.unsqueeze(0),
            position_ids=gen_position_ids,
            past_key_values=ref.past_key_values,
            use_cache=True,
        )
        torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.1, rtol=0.1)
