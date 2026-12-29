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
from tensorrt_llm._torch.models import modeling_phi3
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig

# 96 values per attention head, as in Phi-3-mini (3072 hidden / 32 heads).
PHI3_TINY_CONFIG = {
    "architectures": ["Phi3ForCausalLM"],
    "hidden_size": 384,
    "intermediate_size": 768,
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
PROMPT = [100, 200, 300, 100, 200, 100, 400, 500]
DECODE_TOKEN = 600
TOKENS_PER_BLOCK = 32
REQUEST_ID = 0


@pytest.fixture(scope="module")
def hf_phi3() -> transformers.Phi3ForCausalLM:
    """Seeded Transformers reference shared by both backend cases."""
    return _make_hf_phi3(PHI3_TINY_CONFIG)


def _make_hf_phi3(config_dict: dict) -> transformers.Phi3ForCausalLM:
    torch.random.manual_seed(0)
    config = transformers.Phi3Config.from_dict(config_dict)
    # Create the parameters in BF16 rather than casting the model afterwards,
    # which would also round the reference's FP32 rotary inverse frequencies.
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = transformers.Phi3ForCausalLM(config).eval()
    finally:
        torch.set_default_dtype(default_dtype)
    model.to(device="cuda")
    model.init_weights()
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    return model


def _build_phi3(
    hf_phi3: transformers.Phi3ForCausalLM, backend: str
) -> modeling_phi3.Phi3ForCausalLM:
    model_config = model_config_lib.ModelConfig(
        pretrained_config=hf_phi3.config, attn_backend=backend
    )
    phi3 = modeling_phi3.Phi3ForCausalLM(model_config).to("cuda")
    phi3.load_weights(hf_phi3.state_dict())
    return phi3


def _create_kv_cache_manager(
    exit_stack: contextlib.ExitStack,
    config: transformers.Phi3Config,
    decode_steps: int = 1,
    prompt_len: int = len(PROMPT),
) -> KVCacheManagerV2:
    seq_len = prompt_len + decode_steps
    capacity = ((seq_len + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK) * TOKENS_PER_BLOCK
    kv_cache_manager = KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_tokens=capacity),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=capacity,
        max_batch_size=1,
        mapping=mapping_lib.Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.BF16,
    )
    exit_stack.callback(kv_cache_manager.shutdown)
    # Reserve the prompt and decode steps. Callbacks run in reverse, so
    # the dummy request is released before the pool shuts down.
    for request in kv_cache_manager.add_dummy_requests([REQUEST_ID], [seq_len]):
        exit_stack.callback(kv_cache_manager.free_resources, request)
    return kv_cache_manager


def _attn_metadata(
    backend: str,
    kv_cache_manager: KVCacheManagerV2,
    num_new_tokens: int,
    num_cached_tokens: int,
    prompt_len: int = len(PROMPT),
) -> AttentionMetadata:
    attn_metadata = attention_utils.get_attention_backend(backend).Metadata(
        seq_lens=torch.tensor([num_new_tokens], dtype=torch.int),
        num_contexts=int(num_cached_tokens == 0),
        kv_cache_params=metadata_lib.KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[num_cached_tokens]
        ),
        max_num_requests=1,
        # The prompt is the largest batch either step runs.
        max_num_tokens=prompt_len,
        kv_cache_manager=kv_cache_manager,
        request_ids=[REQUEST_ID],
        prompt_lens=[prompt_len],
    )
    attn_metadata.prepare()
    return attn_metadata


def _forward(
    phi3: modeling_phi3.Phi3ForCausalLM,
    attn_metadata: AttentionMetadata,
    input_ids: list[int],
    first_position: int,
) -> torch.Tensor:
    # Serving passes int32 positions.
    position_ids = torch.arange(
        first_position, first_position + len(input_ids), dtype=torch.int32, device="cuda"
    ).unsqueeze(0)
    return phi3.forward(
        input_ids=torch.tensor(input_ids, dtype=torch.int, device="cuda"),
        position_ids=position_ids,
        attn_metadata=attn_metadata,
    )


@torch.no_grad()
def test_phi3_vanilla_allclose_to_hf(hf_phi3: transformers.Phi3ForCausalLM) -> None:
    """Unfused RoPE (VANILLA) needs the decoder to forward position_ids to attention."""
    backend = "VANILLA"
    phi3 = _build_phi3(hf_phi3, backend)
    prompt_ids = torch.tensor([PROMPT], device="cuda")

    with contextlib.ExitStack() as exit_stack:
        kv_cache_manager = _create_kv_cache_manager(exit_stack, hf_phi3.config)

        logits = _forward(
            phi3, _attn_metadata(backend, kv_cache_manager, len(PROMPT), 0), PROMPT, 0
        )
        ref = hf_phi3.forward(input_ids=prompt_ids, use_cache=True)
        torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.1, rtol=0.1)

        logits = _forward(
            phi3,
            _attn_metadata(backend, kv_cache_manager, 1, len(PROMPT)),
            [DECODE_TOKEN],
            len(PROMPT),
        )
        ref = hf_phi3.forward(
            input_ids=torch.tensor([[DECODE_TOKEN]], device="cuda"),
            past_key_values=ref.past_key_values,
            use_cache=True,
        )
        torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.1, rtol=0.1)


@torch.no_grad()
def test_phi3_trtllm_fused_rope_unaffected(hf_phi3: transformers.Phi3ForCausalLM) -> None:
    """The fused backend takes positions from metadata and must not also rotate in Python."""
    backend = "TRTLLM"
    phi3 = _build_phi3(hf_phi3, backend)
    for layer in phi3.model.layers:
        assert layer.self_attn.rope_fusion
        assert layer.self_attn.rotary_emb is None

    with contextlib.ExitStack() as exit_stack:
        kv_cache_manager = _create_kv_cache_manager(exit_stack, hf_phi3.config)
        logits = _forward(
            phi3, _attn_metadata(backend, kv_cache_manager, len(PROMPT), 0), PROMPT, 0
        )
    ref = hf_phi3.forward(input_ids=torch.tensor([PROMPT], device="cuda"))
    torch.testing.assert_close(logits, ref.logits[:, -1].float(), atol=0.1, rtol=0.1)


@torch.no_grad()
def test_phi3_unfused_sliding_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """MMHA must read the same positions that unfused prefill wrote past the window."""
    monkeypatch.setenv("TLLM_FMHA_LIBS", "unfused,mmha")
    window = 5
    # One layer exercises both cache pages without feeding BF16 attention
    # differences into another layer's QKV projection.
    reference = _make_hf_phi3(dict(PHI3_TINY_CONFIG, sliding_window=window, num_hidden_layers=1))
    # The final prefill row and all three decode windows span both KV pages.
    prompt = list(range(100, 100 + TOKENS_PER_BLOCK + 1))
    decode_tokens = [DECODE_TOKEN, 700, 800]
    steps = [prompt, *[[token] for token in decode_tokens]]

    hf_logits = []
    past = None
    for tokens in steps:
        output = reference.forward(
            input_ids=torch.tensor([tokens], device="cuda"), past_key_values=past, use_cache=True
        )
        hf_logits.append(output.logits[:, -1].float())
        past = output.past_key_values

    def visible_keys(
        cache: KVCacheManagerV2, metadata: AttentionMetadata, end: int
    ) -> torch.Tensor:
        # Copy the last query's keys before the next step can overwrite a slot.
        layers = []
        for layer in range(reference.config.num_hidden_layers):
            blocks = cache.get_batch_cache_indices([REQUEST_ID], layer_idx=layer)[0]
            kv = cache.get_buffers(layer, kv_layout=metadata.kv_layout)
            assert kv is not None
            keys = kv[:, 0]
            if metadata.kv_layout == "HND":
                keys = keys.transpose(1, 2)
            rows = []
            for position in range(end - window, end):
                page, slot = divmod(position, TOKENS_PER_BLOCK)
                rows.append(keys[blocks[page], slot])
            layers.append(torch.stack(rows))
        return torch.stack(layers)

    def run(backend: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        model = _build_phi3(reference, backend)
        with contextlib.ExitStack() as stack:
            cache = _create_kv_cache_manager(
                stack, reference.config, decode_steps=len(decode_tokens), prompt_len=len(prompt)
            )
            results = []
            cached = 0
            for tokens in steps:
                metadata = _attn_metadata(
                    backend, cache, len(tokens), cached, prompt_len=len(prompt)
                )
                logits = _forward(model, metadata, tokens, cached).clone()
                cached += len(tokens)
                results.append((logits, visible_keys(cache, metadata, cached)))
            return results

    vanilla = run("VANILLA")
    actual = run("TRTLLM")
    atol = rtol = 0.1
    for step, ((result, keys), (baseline, vanilla_keys), hf) in enumerate(
        zip(actual, vanilla, hf_logits, strict=True)
    ):
        phase = f"{len(prompt)}-token prefill" if step == 0 else f"decode {step}"
        for name, expected in (("VANILLA", baseline), ("cached HF", hf)):
            try:
                torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)
            except AssertionError as error:
                if (
                    result.shape != expected.shape
                    or result.dtype != expected.dtype
                    or result.device != expected.device
                ):
                    raise AssertionError(f"{phase}, TRTLLM vs {name}: {error}") from error

                prefix = prompt + decode_tokens[:step]
                recomputed = reference.forward(
                    input_ids=torch.tensor([prefix], device="cuda"), use_cache=False
                )
                full = recomputed.logits[:, -1].float()
                close = torch.isclose(result, expected, atol=atol, rtol=rtol)
                diff = (result - expected).abs().masked_fill(close, -1)
                index = int(diff.argmax().item())
                key_errors = (keys.float() - vanilla_keys.float()).abs().amax(dim=(-2, -1))
                vanilla_diff = (baseline[0, index] - hf[0, index]).abs().item()
                hf_close = torch.allclose(hf, full, atol=atol, rtol=rtol)
                raise AssertionError(
                    f"{phase}, TRTLLM vs {name} at (0, {index}): "
                    f"TRTLLM={result[0, index].item()}, VANILLA={baseline[0, index].item()}, "
                    f"cached HF={hf[0, index].item()}, full HF={full[0, index].item()}. "
                    f"VANILLA vs cached HF abs diff={vanilla_diff}. "
                    f"Cached vs full HF allclose={hf_close}, "
                    f"max abs diff={(hf - full).abs().max().item()}. "
                    f"TRTLLM vs VANILLA key max abs diff per layer at positions "
                    f"{len(prefix) - window}-{len(prefix) - 1}: {key_errors.tolist()}.\n{error}"
                ) from error
