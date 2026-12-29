# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only unit tests for load-time rejection of unsupported LoRA configurations."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_exaone4 import Exaone4ForCausalLM
from tensorrt_llm._torch.models.modeling_nemotron_nas import NemotronNASForCausalLM
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm.llmapi.llm_args import QSASparseAttentionConfig

pytestmark = pytest.mark.cpu_only


def _block_config(
    *,
    attn_no_op: bool = False,
    attn_linear: bool = False,
    ffn_no_op: bool = False,
    ffn_linear: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        attention=SimpleNamespace(
            no_op=attn_no_op,
            replace_with_linear=attn_linear,
            n_heads_in_group=None if (attn_no_op or attn_linear) else 2,
        ),
        ffn=SimpleNamespace(
            no_op=ffn_no_op,
            replace_with_linear=ffn_linear,
            ffn_mult=None if (ffn_no_op or ffn_linear) else 2.0,
        ),
    )


def _nemotron_nas_config(block_configs: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(
        model_type="nemotron-nas",
        vocab_size=128,
        hidden_size=256,
        intermediate_size=None,
        num_hidden_layers=len(block_configs),
        num_attention_heads=4,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
        block_configs=block_configs,
    )


def _exaone4_config() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="exaone4",
        vocab_size=128,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        sliding_window=None,
        sliding_window_pattern=None,
        layer_types=["full_attention"],
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )


def _qsa_pretrained_config() -> SimpleNamespace:
    return SimpleNamespace(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=512,
        indexer_compress_ratio=4,
    )


def _lora_config() -> LoraConfig:
    return LoraConfig(lora_target_modules=["attn_dense"], max_lora_rank=8)


def _cpu_attention_backend() -> Mock:
    return Mock(**{"support_fused_qkv.return_value": True})


@pytest.mark.parametrize(
    ("block_configs", "expected_match"),
    [
        ([_block_config(attn_linear=True), _block_config()], "LinearAttention with LoRA"),
        ([_block_config(ffn_linear=True), _block_config()], "LinearMLP with LoRA"),
    ],
    ids=["linear-attention", "linear-mlp"],
)
def test_nemotron_nas_rejects_lora_with_replace_with_linear_at_load(
    block_configs: list[SimpleNamespace], expected_match: str
) -> None:
    model_config = ModelConfig(
        pretrained_config=_nemotron_nas_config(block_configs),
        lora_config=_lora_config(),
        skip_create_weights_in_init=True,
    )
    with patch(
        "tensorrt_llm._torch.attention.attention.create_attention",
        return_value=_cpu_attention_backend(),
    ):
        with pytest.raises(ValueError, match=expected_match):
            NemotronNASForCausalLM(model_config)


@pytest.mark.parametrize(
    ("block_configs", "lora_config"),
    [
        ([_block_config(attn_no_op=True), _block_config(ffn_no_op=True)], _lora_config()),
        ([_block_config(attn_no_op=True, attn_linear=True), _block_config()], _lora_config()),
        ([_block_config(ffn_no_op=True, ffn_linear=True), _block_config()], _lora_config()),
        ([_block_config(attn_linear=True), _block_config(ffn_linear=True)], None),
    ],
    ids=[
        "noop-with-lora",
        "attn-noop-overrides-linear-with-lora",
        "ffn-noop-overrides-linear-with-lora",
        "linear-without-lora",
    ],
)
def test_nemotron_nas_allows_supported_lora_and_non_lora_configurations(
    block_configs: list[SimpleNamespace], lora_config: LoraConfig | None
) -> None:
    model_config = ModelConfig(
        pretrained_config=_nemotron_nas_config(block_configs),
        lora_config=lora_config,
        skip_create_weights_in_init=True,
    )
    with patch(
        "tensorrt_llm._torch.attention.attention.create_attention",
        return_value=_cpu_attention_backend(),
    ):
        model = NemotronNASForCausalLM(model_config)
    assert isinstance(model, NemotronNASForCausalLM)


def test_exaone4_rejects_lora_at_load_and_allows_without_lora() -> None:
    with (
        patch(
            "tensorrt_llm._torch.attention.attention.create_attention",
            return_value=_cpu_attention_backend(),
        ),
        patch("torch.cuda.Stream", return_value=Mock()),
        patch("torch.cuda.Event", return_value=Mock()),
    ):
        no_lora_model = Exaone4ForCausalLM(
            ModelConfig(
                pretrained_config=_exaone4_config(),
                lora_config=None,
                skip_create_weights_in_init=True,
            )
        )
        assert isinstance(no_lora_model, Exaone4ForCausalLM)

        with pytest.raises(ValueError, match="LoRA is not supported for Exaone4Attention"):
            Exaone4ForCausalLM(
                ModelConfig(
                    pretrained_config=_exaone4_config(),
                    lora_config=_lora_config(),
                    skip_create_weights_in_init=True,
                )
            )


def test_qsa_sparse_attention_rejects_decoder_lora_at_init_and_allows_controls() -> None:
    with patch(
        "tensorrt_llm._torch.attention.attention.create_attention",
        return_value=_cpu_attention_backend(),
    ):
        no_lora_attn = Attention(
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=512,
            bias=False,
            layer_idx=0,
            dtype=torch.bfloat16,
            config=ModelConfig(
                pretrained_config=_qsa_pretrained_config(),
                sparse_attention_config=QSASparseAttentionConfig(),
                lora_config=None,
                skip_create_weights_in_init=True,
            ),
        )
        assert isinstance(no_lora_attn, Attention)

        encoder_attn = Attention(
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=512,
            bias=False,
            layer_idx=0,
            dtype=torch.bfloat16,
            config=ModelConfig(
                pretrained_config=_qsa_pretrained_config(),
                sparse_attention_config=QSASparseAttentionConfig(),
                lora_config=_lora_config(),
                skip_create_weights_in_init=True,
            ),
            register_to_config=False,
        )
        assert isinstance(encoder_attn, Attention)

        with pytest.raises(ValueError, match="QSA sparse attention does not support LoRA"):
            Attention(
                hidden_size=256,
                num_attention_heads=4,
                num_key_value_heads=4,
                max_position_embeddings=512,
                bias=False,
                layer_idx=0,
                dtype=torch.bfloat16,
                config=ModelConfig(
                    pretrained_config=_qsa_pretrained_config(),
                    sparse_attention_config=QSASparseAttentionConfig(),
                    lora_config=_lora_config(),
                    skip_create_weights_in_init=True,
                ),
            )
