# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real forwards of tiny models whose layers read token ids after the embedding.

A prompt-embedding row goes through the engine's overlay
(``DecoderRunner._apply_prompt_embeds_overlay``); plain requests in the same
batch must be unaffected.
"""

from types import SimpleNamespace
from typing import Optional

import torch
from transformers import Gemma4ForCausalLM as HFGemma4
from transformers import Gemma4TextConfig

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.gemma4_weight_mapper import Gemma4HfWeightMapper
from tensorrt_llm._torch.models.modeling_gemma4 import Gemma4ForCausalLM
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

_GEMMA4_PLE_CONFIG = {
    "model_type": "gemma4_text",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "global_head_dim": 64,
    "num_global_key_value_heads": 2,
    "hidden_activation": "gelu_pytorch_tanh",
    "max_position_embeddings": 1024,
    "rms_norm_eps": 1e-6,
    "sliding_window": 128,
    "attention_k_eq_v": False,
    "enable_moe_block": False,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 32,
    "vocab_size_per_layer_input": 1024,
    "use_double_wide_mlp": False,
    "final_logit_softcapping": None,
    "use_bidirectional_attention": None,
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
    },
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
    "attention_bias": False,
    "attention_dropout": 0.0,
}


def _build_kv_cache_manager(config: Gemma4TextConfig, num_blocks: int, batch_size: int):
    tokens_per_block = 32
    max_seq_len = num_blocks * tokens_per_block
    kv_cache_config = KvCacheConfig(max_tokens=max_seq_len, enable_block_reuse=False)
    return KVCacheManagerV2(
        kv_cache_config,
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        max_batch_size=batch_size,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.BF16,
    )


def _make_ple_model() -> tuple[Gemma4ForCausalLM, Gemma4TextConfig]:
    config = Gemma4TextConfig(**_GEMMA4_PLE_CONFIG)
    dtype = config.torch_dtype
    device = torch.device("cuda")
    hf_model = HFGemma4(config).to(dtype).to(device).eval()
    model_config = ModelConfig(
        pretrained_config=config,
        attn_backend="FLASHINFER",
        quant_config=QuantConfig(),
    )
    trt_model = Gemma4ForCausalLM(model_config).to(dtype).to(device)
    wm = Gemma4HfWeightMapper()
    wm.init_model_and_config(trt_model, model_config)
    trt_model.load_weights(hf_model.state_dict(), wm)
    return trt_model, config


def _gemma4_context_logits(
    model: torch.nn.Module,
    config: Gemma4TextConfig,
    input_ids: torch.Tensor,
    seq_lens: list[int],
    embed_rows: Optional[torch.Tensor] = None,
    ple_input_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run one context pass; overlay ``embed_rows`` as the engine does."""
    kv_cache_manager = _build_kv_cache_manager(config, num_blocks=2, batch_size=len(seq_lens))
    try:
        request_ids = list(range(1, len(seq_lens) + 1))
        kv_cache_manager.add_dummy_requests(request_ids, seq_lens)
        positions = torch.cat([torch.arange(n, dtype=torch.int32) for n in seq_lens]).cuda()
        attn_metadata = get_attention_backend("FLASHINFER").Metadata(
            seq_lens=torch.tensor(seq_lens, dtype=torch.int),
            num_contexts=len(seq_lens),
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[0] * len(seq_lens)
            ),
            max_num_requests=len(seq_lens),
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=seq_lens,
        )
        with torch.inference_mode():
            attn_metadata.prepare()
            return model.forward(
                position_ids=positions.unsqueeze(0),
                attn_metadata=attn_metadata,
                **_forward_inputs(model, input_ids, embed_rows, ple_input_ids),
            ).float()
    finally:
        kv_cache_manager.shutdown()


def _forward_inputs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    embed_rows: Optional[torch.Tensor],
    ple_input_ids: Optional[torch.Tensor],
) -> dict[str, Optional[torch.Tensor]]:
    """Return forward kwargs, overlaying ``embed_rows`` through the engine's overlay."""
    if embed_rows is not None:
        # Rows equal to the token embedding: only the side channel can differ.
        return DecoderRunner._apply_prompt_embeds_overlay(
            SimpleNamespace(_model=model),
            {"input_ids": input_ids},
            embed_rows,
            model.model.embed_tokens(input_ids[embed_rows]),
        )
    kwargs = {"input_ids": input_ids}
    if ple_input_ids is not None:
        kwargs["ple_input_ids"] = ple_input_ids
    return kwargs


@torch.no_grad()
def test_gemma4_ple_mixed_batch() -> None:
    torch.random.manual_seed(0)
    model, config = _make_ple_model()
    assert model.model.hidden_size_per_layer_input
    plain = torch.tensor([100, 200, 300, 400, 500, 600], dtype=torch.int32)
    embedded = torch.tensor([110, 210, 310, 410, 510, 610, 710], dtype=torch.int32)
    ids = torch.cat([plain, embedded]).cuda()
    seq_lens = [len(plain), len(embedded)]
    rows = torch.tensor([7, 9, 12], dtype=torch.int64).cuda()

    reference_ids = ids.clone()
    reference_ids[rows] = config.pad_token_id
    expected = _gemma4_context_logits(model, config, ids, seq_lens, ple_input_ids=reference_ids)
    got = _gemma4_context_logits(model, config, ids, seq_lens, embed_rows=rows)
    plain_only = _gemma4_context_logits(model, config, ids, seq_lens)

    # Embedding rows see pad in the per-layer embedding, as image rows do.
    torch.testing.assert_close(got, expected, atol=1e-2, rtol=1e-2)
    # The plain request batched alongside keeps its own per-layer embeddings.
    torch.testing.assert_close(got[0], plain_only[0], atol=1e-2, rtol=1e-2)
    # Dropping the per-layer embedding would change the embedded request.
    assert not torch.allclose(got[1], plain_only[1], atol=1e-2, rtol=1e-2)
