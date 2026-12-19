# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import sys
import types

import pytest
import torch

from tensorrt_llm._torch.visual_gen.models.qwen_image_21.config import (
    DEFAULT_NUM_INFERENCE_STEPS,
    QwenImage21PipelineConfig,
)
from tensorrt_llm._torch.visual_gen.models.qwen_image_21.pipeline_qwen_image_21 import (
    QwenImage21Pipeline,
    _resolve_qwen_image_21_vae_fallback,
)
from tensorrt_llm._torch.visual_gen.models.qwen_image_21.transformer_qwen_image_21 import (
    QwenImage21Transformer2DModel,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline


@pytest.mark.cpu_only
def test_qwen_image_21_pipeline_runtime_contract_is_native_t2i_default():
    """Check the text-to-image defaults and registered component classes."""

    assert QwenImage21Pipeline.DEFAULT_GENERATION_PARAMS["guidance_scale"] == 1.0
    assert QwenImage21Pipeline.default_num_inference_steps == 40
    assert DEFAULT_NUM_INFERENCE_STEPS == 40
    assert QwenImage21PipelineConfig().num_inference_steps == 40
    assert QwenImage21Pipeline.DEFAULT_GENERATION_PARAMS["num_inference_steps"] == 40
    assert (
        inspect.signature(QwenImage21Pipeline.forward).parameters["num_inference_steps"].default
        == 40
    )
    assert QwenImage21Pipeline.transformer_class is QwenImage21Transformer2DModel
    assert QwenImage21Pipeline.scheduler_class.__name__ == "QwenImage21FlowMatchEulerScheduler"

    pipeline = object.__new__(QwenImage21Pipeline)
    pipeline.vae_scale_factor = 16
    pipeline.latent_channels = 64
    runtime_config = QwenImage21Pipeline._qwen_image_21_runtime_config(pipeline)

    assert runtime_config["pipeline_class_name"] == "QwenImage21Pipeline"
    assert runtime_config["scheduler"] == "QwenImage21FlowMatchEulerScheduler"
    assert runtime_config["image_vae"] == "diffusers.AutoencoderKLQwenImage21 fallback"
    assert "DiffusionPipeline" not in repr(runtime_config)


@pytest.mark.cpu_only
def test_qwen_image_21_vae_fallback_requires_model_index_symbol(monkeypatch):
    """The declared Qwen-Image-2.1 VAE symbol is the only accepted fallback.

    Qwen-Image 2.1 checkpoints declare ``AutoencoderKLQwenImage21`` and use a
    64-channel 2.1 VAE.  The older ``AutoencoderKLQwenImage`` class is a
    different architecture and must not be silently accepted for runtime decode.
    """

    fake_diffusers = types.ModuleType("diffusers")

    class AutoencoderKLQwenImage21:
        pass

    class AutoencoderKLQwenImage:
        pass

    fake_diffusers.AutoencoderKLQwenImage21 = AutoencoderKLQwenImage21
    fake_diffusers.AutoencoderKLQwenImage = AutoencoderKLQwenImage
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    vae_cls, vae_name = _resolve_qwen_image_21_vae_fallback()

    assert vae_cls is AutoencoderKLQwenImage21
    assert vae_name == "diffusers.AutoencoderKLQwenImage21"


@pytest.mark.cpu_only
def test_qwen_image_21_vae_fallback_rejects_qwen_image_1x_alias(monkeypatch):
    """Diffusers 0.40.x ``AutoencoderKLQwenImage`` is not compatible with 2.1 weights."""

    fake_diffusers = types.ModuleType("diffusers")

    class AutoencoderKLQwenImage:
        pass

    fake_diffusers.AutoencoderKLQwenImage = AutoencoderKLQwenImage
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    with pytest.raises(ImportError, match="AutoencoderKLQwenImage21"):
        _resolve_qwen_image_21_vae_fallback()


@pytest.mark.cpu_only
def test_qwen_image_21_transformer_checkpoint_norm_keys_keep_distinct_semantics():
    """Checkpoint-facing keys distinguish regular attention RMSNorm and zero-centered text RMSNorm."""

    transformer = QwenImage21Transformer2DModel(
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        context_in_dim=16,
        in_channels=4,
        out_channels=4,
        axes_dims_rope=(2, 6, 8),
    )
    state = transformer.state_dict()

    assert "transformer_blocks.0.attn.norm_q.weight" in state
    assert "transformer_blocks.0.attn.norm_k.weight" in state
    assert "txt_in.text_norm.weight" in state
    torch.testing.assert_close(state["transformer_blocks.0.attn.norm_q.weight"], torch.ones(8))
    torch.testing.assert_close(state["transformer_blocks.0.attn.norm_k.weight"], torch.ones(8))
    torch.testing.assert_close(state["txt_in.text_norm.weight"], torch.zeros(16))


@pytest.mark.cpu_only
def test_prompt_extraction_keeps_token_and_mask_alignment():
    pipeline = QwenImage21Pipeline.__new__(QwenImage21Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = types.SimpleNamespace(torch_dtype=torch.float32)
    pipeline.prompt_template_t2i = "{}"
    pipeline.tokenizer_max_length = 16
    pipeline._drop_idx = 2
    pipeline._img_token_id = 99
    ids = torch.tensor([[1, 2, 3, 99, 5, 6], [0, 0, 1, 2, 99, 7]])
    inputs = types.SimpleNamespace(
        input_ids=ids, attention_mask=ids.ne(0), to=lambda device: inputs
    )
    pipeline.processor = lambda **kwargs: inputs

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = types.SimpleNamespace(norm=torch.nn.Identity())

        def forward(self, **kwargs):
            rows = torch.arange(12, dtype=torch.float32).reshape(2, 6, 1)
            return types.SimpleNamespace(hidden_states=[self.model.norm(rows)])

    pipeline.text_encoder = Encoder()
    embeds, mask, slots = pipeline._encode_prompt(["long", "short"], torch.device("cpu"), 3)
    assert embeds.squeeze(-1).tolist() == [[2, 3, 4], [10, 11, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert slots.tolist() == [[False, True, False], [True, False, False]]


@pytest.mark.cpu_only
def test_distilled_schedule_is_rejected_before_loading_components(tmp_path):
    (tmp_path / "model_index.json").write_text('{"sample_sigmas":[1.0,0.5]}')
    pipeline = object.__new__(QwenImage21Pipeline)
    with pytest.raises(ValueError, match="sample_sigmas"):
        pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "group, field, value",
    [
        ("parallel", "tp_size", 2),
        ("parallel", "text_encoder_tp_size", 2),
        ("parallel", "ulysses_size", 2),
        ("parallel", "ring_size", 2),
        ("parallel", "attn2d_size", (2, 1)),
        ("attention", "backend", "FA4"),
        ("attention", "sparse_attention_config", object()),
        ("attention", "quant_attention_config", object()),
    ],
)
def test_unsupported_parallelism_and_attention(group, field, value):
    config = types.SimpleNamespace(
        cache_backend=None,
        cpu_offload_config=types.SimpleNamespace(enable=False),
        cuda_graph=types.SimpleNamespace(enable=False),
        parallel=types.SimpleNamespace(
            tp_size=1,
            text_encoder_tp_size=1,
            ulysses_size=1,
            ring_size=1,
            attn2d_size=(1, 1),
            parallel_vae_size=1,
        ),
        attention=types.SimpleNamespace(
            backend="VANILLA", quant_attention_config=None, sparse_attention_config=None
        ),
    )
    setattr(getattr(config, group), field, value)
    with pytest.raises(ValueError, match=field):
        QwenImage21Pipeline(config)


@pytest.mark.cpu_only
def test_dynamic_batching_is_disabled():
    pipeline = object.__new__(QwenImage21Pipeline)
    assert pipeline.supports_dynamic_batching is False


@pytest.mark.cpu_only
def test_post_load_uses_base_hook_not_qwen_image_1x(monkeypatch):
    calls = []
    monkeypatch.setattr(BasePipeline, "post_load_weights", lambda self: calls.append(self))
    pipeline = object.__new__(QwenImage21Pipeline)
    pipeline.post_load_weights()
    assert calls == [pipeline]


@pytest.mark.cpu_only
@pytest.mark.parametrize("option", ["cache_backend", "cpu_offload_config", "cuda_graph"])
def test_unsupported_options_fail_before_pipeline_initialization(option):
    config = types.SimpleNamespace(
        cache_backend=None,
        cpu_offload_config=types.SimpleNamespace(enable=False),
        cuda_graph=types.SimpleNamespace(enable=False),
    )
    if option == "cache_backend":
        config.cache_backend = "teacache"
    else:
        getattr(config, option).enable = True
    with pytest.raises(ValueError, match="does not support"):
        QwenImage21Pipeline(config)


@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.cpu_only), "cuda"])
def test_latents_accept_cpu_generator(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pipeline = object.__new__(QwenImage21Pipeline)
    pipeline.vae_scale_factor = 16
    actual, _ = pipeline._prepare_latents(
        1, 4, 32, 32, torch.float32, torch.device(device), torch.Generator().manual_seed(42)
    )
    expected = torch.randn((1, 1, 4, 2, 2), generator=torch.Generator().manual_seed(42))
    expected = pipeline._pack_latents(expected, 1, 4, 2, 2)
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.cpu_only
def test_decode_preserves_alpha():
    pipeline = QwenImage21Pipeline.__new__(QwenImage21Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.vae_scale_factor = 16
    pipeline.vae = types.SimpleNamespace(
        dtype=torch.float32,
        config=types.SimpleNamespace(z_dim=4, latents_mean=[0] * 4, latents_std=[1] * 4),
        decode=lambda *args, **kwargs: (torch.zeros(1, 4, 1, 32, 32),),
    )
    output = pipeline._decode_latents(torch.zeros(1, 4, 4), 32, 32)
    assert output.shape == (1, 32, 32, 4)
    assert torch.all(output[..., 3] == 128)
