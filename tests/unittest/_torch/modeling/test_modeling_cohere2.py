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
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.models import modeling_cohere2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig

COHERE2_TINY_CONFIG = {
    "architectures": ["Cohere2ForCausalLM"],
    "hidden_size": 384,
    "intermediate_size": 768,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 1024,
    "max_position_embeddings": 4096,
    "rope_theta": 50000.0,
    "layer_norm_eps": 1e-5,
    "attention_bias": False,
    "hidden_act": "silu",
    "logit_scale": 0.25,
    "pad_token_id": 0,
    # One RoPE layer and one NoPE layer. The window is wider than the prompt.
    "layer_types": ["sliding_attention", "full_attention"],
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    # Wider than the 0.02 default so positional effects show up in the logits.
    "initializer_range": 0.1,
}
PROMPT = [100, 200, 300, 100, 200, 100, 400, 500]
DECODE_TOKEN = 600
TOKENS_PER_BLOCK = 32
REQUEST_ID = 0


@pytest.fixture(scope="module")
def hf_cohere2() -> transformers.Cohere2ForCausalLM:
    """Seeded Transformers reference shared by both backend cases."""
    torch.random.manual_seed(0)
    config = transformers.Cohere2Config.from_dict(COHERE2_TINY_CONFIG)
    # Create the parameters in BF16 rather than casting the model afterwards,
    # which would also round the reference's FP32 rotary inverse frequencies.
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = transformers.Cohere2ForCausalLM(config).eval()
    finally:
        torch.set_default_dtype(default_dtype)
    model.to(device="cuda")
    model.init_weights()
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    return model


def _build_cohere2(
    hf_cohere2: transformers.Cohere2ForCausalLM, backend: str
) -> modeling_cohere2.Cohere2ForCausalLM:
    model_config = model_config_lib.ModelConfig(
        pretrained_config=hf_cohere2.config, attn_backend=backend
    )
    cohere2 = modeling_cohere2.Cohere2ForCausalLM(model_config).to("cuda")
    cohere2.load_weights(hf_cohere2.state_dict())
    return cohere2


def _create_kv_cache_manager(
    exit_stack: contextlib.ExitStack, config: transformers.Cohere2Config
) -> KVCacheManagerV2:
    kv_cache_manager = KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_tokens=TOKENS_PER_BLOCK),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=TOKENS_PER_BLOCK,
        max_batch_size=1,
        mapping=mapping_lib.Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.BF16,
    )
    exit_stack.callback(kv_cache_manager.shutdown)
    # Room for the prompt and one decoded token. Callbacks run in reverse, so
    # the dummy request is released before the pool shuts down.
    for request in kv_cache_manager.add_dummy_requests([REQUEST_ID], [len(PROMPT) + 1]):
        exit_stack.callback(kv_cache_manager.free_resources, request)
    return kv_cache_manager


def _attn_metadata(
    backend: str,
    kv_cache_manager: KVCacheManagerV2,
    num_new_tokens: int,
    num_cached_tokens: int,
) -> AttentionMetadata:
    attn_metadata = attention_utils.get_attention_backend(backend).Metadata(
        seq_lens=torch.tensor([num_new_tokens], dtype=torch.int),
        num_contexts=int(num_cached_tokens == 0),
        kv_cache_params=metadata_lib.KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[num_cached_tokens]
        ),
        max_num_requests=1,
        # The prompt is the largest batch either step runs.
        max_num_tokens=len(PROMPT),
        kv_cache_manager=kv_cache_manager,
        request_ids=[REQUEST_ID],
        prompt_lens=[len(PROMPT)],
    )
    attn_metadata.prepare()
    return attn_metadata


def _forward(
    cohere2: modeling_cohere2.Cohere2ForCausalLM,
    attn_metadata: AttentionMetadata,
    input_ids: list[int],
    first_position: int,
) -> torch.Tensor:
    # Serving passes int32 positions.
    position_ids = torch.arange(
        first_position, first_position + len(input_ids), dtype=torch.int32, device="cuda"
    ).unsqueeze(0)
    return cohere2.forward(
        input_ids=torch.tensor(input_ids, dtype=torch.int, device="cuda"),
        position_ids=position_ids,
        attn_metadata=attn_metadata,
    )


@torch.no_grad()
def test_cohere2_vanilla_allclose_to_hf(hf_cohere2: transformers.Cohere2ForCausalLM) -> None:
    """Unfused RoPE (VANILLA) rotates adjacent pairs on RoPE layers and skips NoPE layers."""
    backend = "VANILLA"
    cohere2 = _build_cohere2(hf_cohere2, backend)
    rope_layer, nope_layer = cohere2.model.layers
    assert rope_layer.self_attn.rotary_emb is not None
    assert nope_layer.self_attn.rotary_emb is None
    prompt_ids = torch.tensor([PROMPT], device="cuda")

    with contextlib.ExitStack() as exit_stack:
        kv_cache_manager = _create_kv_cache_manager(exit_stack, hf_cohere2.config)

        logits = _forward(
            cohere2, _attn_metadata(backend, kv_cache_manager, len(PROMPT), 0), PROMPT, 0
        )
        ref = hf_cohere2.forward(input_ids=prompt_ids, use_cache=True)
        torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.03, rtol=0.03)

        logits = _forward(
            cohere2,
            _attn_metadata(backend, kv_cache_manager, 1, len(PROMPT)),
            [DECODE_TOKEN],
            len(PROMPT),
        )
        ref = hf_cohere2.forward(
            input_ids=torch.tensor([[DECODE_TOKEN]], device="cuda"),
            past_key_values=ref.past_key_values,
            use_cache=True,
        )
        torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.03, rtol=0.03)


@torch.no_grad()
def test_cohere2_trtllm_fused_rope_unaffected(hf_cohere2: transformers.Cohere2ForCausalLM) -> None:
    """The fused backend takes positions from metadata and must not also rotate in Python."""
    backend = "TRTLLM"
    cohere2 = _build_cohere2(hf_cohere2, backend)
    for layer in cohere2.model.layers:
        assert layer.self_attn.rope_fusion
        assert layer.self_attn.rotary_emb is None

    with contextlib.ExitStack() as exit_stack:
        kv_cache_manager = _create_kv_cache_manager(exit_stack, hf_cohere2.config)
        logits = _forward(
            cohere2, _attn_metadata(backend, kv_cache_manager, len(PROMPT), 0), PROMPT, 0
        )
    ref = hf_cohere2.forward(input_ids=torch.tensor([PROMPT], device="cuda"))
    torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.03, rtol=0.03)
