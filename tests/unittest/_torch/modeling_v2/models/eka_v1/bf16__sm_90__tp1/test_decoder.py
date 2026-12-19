# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check packed decoder order, state ownership and reusing a released slot."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.eka_v1 import EkaV1Config

pytestmark = pytest.mark.cpu_only


def _decoder():
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.eka_v1.bf16__sm_90__tp1.modeling import EkaDecoder

    cfg = EkaV1Config(
        architectures=["EkaV1ForCausalLM"],
        dtype="bfloat16",
        hidden_size=32,
        vocab_size=64,
        num_hidden_layers=6,
        hybrid_override_pattern="MEMEM*",
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        mamba_head_dim=2,
        mamba_num_heads=4,
        mamba_num_groups=2,
        mamba_state_dim=3,
        n_routed_experts=8,
        n_shared_experts=2,
        moe_latent_size=16,
        moe_intermediate_size=12,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_rope_head_dim=64,
        qk_nope_head_dim=8,
        v_head_dim=8,
        rope_theta=10000.0,
        rope_scaling={
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        mtp_num_layers=0,
        num_nextn_predict_layers=0,
    )
    torch.manual_seed(17)
    model = EkaDecoder(ModelConfig(pretrained_config=cfg)).float().eval()
    for index in (0, 2, 4):
        model.layers[index].A.fill_(-1.0)
        model.layers[index].dt_bias.fill_(-0.5)
    return model


class _Cache:
    def __init__(self):
        self.prompts = {}
        self.states = {
            i: SimpleNamespace(
                conv=torch.full((2, 20, 3), torch.nan),
                temporal=torch.full((2, 4, 2, 3), torch.nan),
            )
            for i in (0, 2, 4)
        }
        self.pool = torch.full((4, 1, 4, 1, 80), torch.nan)

    def mamba_layer_cache(self, index):
        return self.states[index]

    def get_buffers(self, index):
        assert index == 5
        return self.pool

    def get_batch_cache_indices(self, request_ids, layer_idx):
        assert layer_idx == 5
        return [{10: [3, 0], 20: [2, 1], 30: [3, 0]}[i] for i in request_ids]

    def step(self, model, requests, chunks, past):
        for req, part, n in zip(requests, chunks, past, strict=True):
            if not n:
                self.prompts[req] = len(part)
        md = SimpleNamespace(
            prompt_lens=[self.prompts[req] for req in requests],
            kv_cache_manager=self,
            seq_lens=torch.tensor([len(chunk) for chunk in chunks]),
            request_ids=requests,
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=past),
            mamba_metadata=SimpleNamespace(
                state_indices=torch.tensor([0 if i == 20 else 1 for i in requests])
            ),
        )
        ids = torch.tensor([token for chunk in chunks for token in chunk])
        positions = torch.cat(
            [torch.arange(n, n + len(chunk)) for n, chunk in zip(past, chunks, strict=True)]
        )
        return model(attn_metadata=md, input_ids=ids, position_ids=positions)


@torch.no_grad()
def test_six_layer_cached_step():
    model = _decoder()
    assert [layer.layer_idx for layer in model.layers] == list(range(6))
    cache = _Cache()
    a, b = [1, 2, 3, 4], [5, 6]
    cache.step(model, [10, 20], [a, b], [0, 0])
    step = cache.step(model, [20, 10], [[7], [8]], [2, 4])
    expected_a = _Cache().step(model, [10], [a + [8]], [0])
    expected_b = _Cache().step(model, [20], [b + [7]], [0])
    torch.testing.assert_close(step, torch.stack([expected_b[-1], expected_a[-1]]))
    new = [12, 13]
    mixed = cache.step(model, [30, 20], [new, [9]], [0, 3])
    torch.testing.assert_close(mixed[:2], _Cache().step(model, [30], [new], [0]))
    torch.testing.assert_close(mixed[-1], _Cache().step(model, [20], [b + [7, 9]], [0])[-1])


@torch.no_grad()
def test_batching_preserves_each_requests_hidden_states():
    """Other sequences must not change a request's projection or expert reductions."""
    model = _decoder()
    batch, a, b = _Cache(), _Cache(), _Cache()
    first, second = [1, 2, 3, 4], [5, 6]
    for requests, parts, past, separate in (
        ([10, 20], [first, second], [0, 0], [a, b]),
        ([20, 10], [[7], [8]], [2, 4], [b, a]),
        ([30, 20], [[12, 13], [9]], [0, 3], [a, b]),
    ):
        expected = torch.cat(
            [
                cache.step(model, [request], [part], [offset])
                for request, part, offset, cache in zip(
                    requests, parts, past, separate, strict=True
                )
            ]
        )
        actual = batch.step(model, requests, parts, past)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
