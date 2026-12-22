# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and executed BF16/quantized routing tests."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from test_common.visual_gen_quantization import (
    ToyAttentionBackend,
    ToyDiT,
    assert_quantization_routes,
    observe_quantization_paths,
)

from tensorrt_llm._torch.visual_gen.attention.attention import Attention
from tensorrt_llm._torch.visual_gen.attention.backends import utils as attention_backend_utils
from tensorrt_llm._torch.visual_gen.attention.backends.utils import is_quant_excluded
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.models.glm_image import GlmImageTransformer2DModel
from tensorrt_llm._torch.visual_gen.models.hunyuan_video1_5 import HunyuanVideo15Transformer3DModel
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen import LinearQuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig, VisualGenArgs


@pytest.mark.cpu_only
@pytest.mark.parametrize("steps", [[-1], [True], [1.5], ["1"], "0,1", None])
def test_quant_ignore_config_validation(steps: object) -> None:
    for factory in (
        lambda: LinearQuantConfig(ignore_steps=steps),
        lambda: QuantAttentionConfig(ignore_steps=steps),
        lambda: VisualGenArgs(quant_config={"quant_algo": "NVFP4", "ignore_steps": steps}),
    ):
        with pytest.raises(ValidationError):
            factory()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mode",
    ["block", "linear_quant_ignore_steps", "attention_quant_ignore_steps", "independent_steps"],
)
def test_quant_ignore_config_yaml_roundtrip(tmp_path: Path, mode: str) -> None:
    linear_ignore = ["blocks.0.ffn.*"] if mode == "block" else []
    attention_ignore = ["blocks.1.attn1"] if mode == "block" else []
    linear_quant_ignore_steps = (
        [0, 19] if mode in ("linear_quant_ignore_steps", "independent_steps") else []
    )
    attention_quant_ignore_steps = (
        [1, 18] if mode in ("attention_quant_ignore_steps", "independent_steps") else []
    )
    path = tmp_path / "quant_ignore.yaml"
    path.write_text(
        "quant_config:\n  quant_algo: NVFP4\n  dynamic: true\n"
        f"  ignore: {linear_ignore}\n  ignore_steps: {linear_quant_ignore_steps}\n"
        "attention_config:\n  backend: FLASHINFER\n  quant_attention_config:\n"
        "    qk_dtype: nvfp4\n    v_dtype: fp8\n"
        f"    ignore: {attention_ignore}\n    ignore_steps: {attention_quant_ignore_steps}\n"
    )
    args = VisualGenArgs.from_yaml(path)
    recipe = args.attention_config.quant_attention_config
    assert recipe.ignore == attention_ignore
    assert recipe.ignore_steps == attention_quant_ignore_steps
    quant, _, dynamic, activations = DiffusionPipelineConfig.load_diffusion_quant_config(
        args.quant_config
    )
    assert quant.exclude_modules == linear_ignore
    assert isinstance(quant, LinearQuantConfig)
    assert quant.ignore_steps == linear_quant_ignore_steps
    assert dynamic and activations
    assert VisualGenArgs.model_validate(args.model_dump()).model_dump() == args.model_dump()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "linear_ignore,attention_ignore,linear_quant_ignore_steps,attention_quant_ignore_steps,typed",
    [
        (["blocks.0.*"], [], [0], [], False),
        (["blocks.0.*"], [], [], [0], True),
        ([], ["blocks.0.*"], [0], [], True),
        ([], ["blocks.0.*"], [], [0], False),
        (["blocks.0.*"], ["blocks.1.*"], [], [], True),
        ([], [], [0], [], False),
        ([], [], [], [1], True),
        ([], [], [0], [1], False),
    ],
)
def test_block_and_step_modes_are_globally_exclusive(
    linear_ignore: list[str],
    attention_ignore: list[str],
    linear_quant_ignore_steps: list[int],
    attention_quant_ignore_steps: list[int],
    typed: bool,
) -> None:
    quant = (
        LinearQuantConfig(
            quant_algo="NVFP4",
            exclude_modules=linear_ignore,
            ignore_steps=linear_quant_ignore_steps,
        )
        if typed
        else {
            "quant_algo": "NVFP4",
            "ignore": linear_ignore,
            "ignore_steps": linear_quant_ignore_steps,
        }
    )
    config = dict(
        quant_config=quant,
        attention_config={
            "backend": "FLASHINFER",
            "quant_attention_config": {
                "qk_dtype": "nvfp4",
                "v_dtype": "fp8",
                "ignore": attention_ignore,
                "ignore_steps": attention_quant_ignore_steps,
            },
        },
    )
    if (linear_ignore or attention_ignore) and (
        linear_quant_ignore_steps or attention_quant_ignore_steps
    ):
        with pytest.raises(ValidationError, match="mutually exclusive"):
            VisualGenArgs(**config)
    else:
        VisualGenArgs(**config)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config",
    [
        {"quant_algo": "NVFP4", "dynamic": False, "ignore_steps": [0]},
        {"ignore_steps": [0]},
    ],
)
def test_linear_steps_require_load_time_quantization(config: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="dynamic weight|explicit quant_algo"):
        DiffusionPipelineConfig.load_diffusion_quant_config(config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("algo,typed", [("W4A16_AWQ", False), ("INT8", True)])
def test_linear_step_quant_algo_support_is_validated_by_loader(algo: str, typed: bool) -> None:
    config = {"quant_algo": algo, "ignore_steps": [0]}
    quant = LinearQuantConfig(**config) if typed else config
    VisualGenArgs(quant_config=quant)
    parsed, _, dynamic, dynamic_activations = DiffusionPipelineConfig._resolve_quant_config(
        quant, None
    )
    assert parsed.quant_algo == algo
    assert isinstance(parsed, LinearQuantConfig)
    assert parsed.ignore_steps == [0]
    assert dynamic
    assert not dynamic_activations


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "algorithm,activation_dynamic",
    [
        ("FP8", False),
        ("FP8_BLOCK_SCALES", False),
        ("FP8_PER_CHANNEL_PER_TOKEN", True),
        ("NVFP4", True),
    ],
)
def test_typed_step_quantization_uses_shared_parser_defaults(
    algorithm: str, activation_dynamic: bool
) -> None:
    typed = LinearQuantConfig(quant_algo=algorithm, group_size=64, ignore_steps=[0, 2])
    parsed, *modes = DiffusionPipelineConfig._resolve_quant_config(typed, None)
    _, *dict_modes = DiffusionPipelineConfig._resolve_quant_config(
        {"quant_algo": algorithm, "group_size": 64, "dynamic": True, "ignore_steps": [0, 2]}, None
    )
    assert parsed.model_dump() == typed.model_dump()
    assert modes == dict_modes == [None, True, activation_dynamic]


@pytest.mark.cpu_only
@pytest.mark.parametrize("algorithm", ["NVFP4", "INT8"])
def test_typed_quantization_preserves_explicit_fields_and_loading_mode(
    algorithm: str,
) -> None:
    typed = LinearQuantConfig(
        quant_algo=algorithm,
        group_size=64,
        exclude_modules=["blocks.0.*"],
    )
    original = typed.model_dump()
    parsed, layer_config, dynamic_weights, dynamic_activations = (
        DiffusionPipelineConfig._resolve_quant_config(typed, None)
    )
    assert parsed.model_dump() == original == typed.model_dump()
    assert layer_config is None
    assert not dynamic_weights and not dynamic_activations


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config",
    [
        {"quant_config": {"quant_algo": "NVFP4", "activation_4over6": {}}},
        {"quant_config": QuantConfig(quant_algo="NVFP4", activation_4over6={})},
        {"quant_config": LinearQuantConfig(quant_algo="NVFP4", activation_4over6={})},
        {"vae_config": {"quant_conv_config": {"quant_algo": "FP8", "activation_4over6": {}}}},
        {"vae_config": {"quant_conv_config": QuantConfig(activation_4over6={})}},
    ],
    ids=["dict", "quant_config", "linear_quant_config", "vae_dict", "vae_quant_config"],
)
def test_activation_4over6_is_rejected(config: dict) -> None:
    with pytest.raises(ValidationError, match="activation_4over6"):
        VisualGenArgs(**config)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "checkpoint",
    [
        {"quant_algo": "NVFP4", "activation_4over6": {}},
        {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "blocks.0.attn.to_q": {"quant_algo": "NVFP4", "activation_4over6": {}}
            },
        },
    ],
)
def test_activation_4over6_from_checkpoint_is_rejected(checkpoint: dict) -> None:
    """The checkpoint path drops unknown keys, so it must reject the recipe itself."""
    with pytest.raises(ValueError, match="activation_4over6"):
        DiffusionPipelineConfig.load_diffusion_quant_config(checkpoint)


@pytest.mark.cpu_only
def test_vae_checkpoint_activation_4over6_applies_only_when_inherited() -> None:
    """A user VAE dictionary that sets quant_algo does not use the checkpoint recipe."""
    checkpoint = {"quant_algo": "NVFP4", "activation_4over6": {}}
    config, _, _ = DiffusionPipelineConfig.load_vae_conv_quant_config(
        {"quant_algo": "NVFP4", "dynamic": True}, checkpoint
    )
    assert config.activation_4over6 is None
    for inherits in ({"dynamic": True}, {"quant_algo": None, "dynamic": True}):
        with pytest.raises(ValueError, match="activation_4over6"):
            DiffusionPipelineConfig.load_vae_conv_quant_config(inherits, checkpoint)


@pytest.mark.cpu_only
def test_wan_vae_checkpoint_activation_4over6_is_rejected(tmp_path: Path, monkeypatch) -> None:
    """Without a user setting, the Wan VAE loader follows the checkpoint and must refuse it."""
    from tensorrt_llm._torch.visual_gen.models.wan import vae_loader

    monkeypatch.delenv(vae_loader.TRTLLM_USE_DIFFUSER_VAE_ENV, raising=False)
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_algo": "NVFP4", "activation_4over6": {}}})
    )
    with pytest.raises(ValueError, match="activation_4over6"):
        vae_loader.load_wan_vae(str(tmp_path), torch.device("cpu"))


@pytest.mark.cpu_only
def test_flux3_variant_rejects_activation_4over6() -> None:
    from tensorrt_llm._torch.visual_gen.models.flux3.variants import variant_quantization_config

    hf_quant_config = {"quantization": {"quant_algo": "NVFP4", "activation_4over6": {}}}
    with pytest.raises(ValueError, match="activation_4over6"):
        variant_quantization_config("nvfp4", hf_quant_config, [])


@pytest.mark.cpu_only
def test_activation_4over6_null_is_accepted() -> None:
    VisualGenArgs(
        quant_config={"quant_algo": "NVFP4", "activation_4over6": None},
        vae_config={"quant_conv_config": {"quant_algo": "FP8", "activation_4over6": None}},
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("attention_only", [False, True])
def test_ignore_steps_reject_diffusion_caching(attention_only: bool) -> None:
    config = (
        {
            "attention_config": {
                "backend": "CUTEDSL",
                "quant_attention_config": {"ignore_steps": [0]},
            }
        }
        if attention_only
        else {"quant_config": {"quant_algo": "NVFP4", "dynamic": True, "ignore_steps": [0]}}
    )
    with pytest.raises(ValidationError, match="diffusion step caching"):
        VisualGenArgs(
            **config,
            cache_config={"cache_backend": "teacache"},
        )


@pytest.mark.cpu_only
def test_linear_ignore_steps_reject_runtime_lora() -> None:
    with pytest.raises(ValidationError, match="runtime LoRA fusion"):
        VisualGenArgs(
            quant_config={"quant_algo": "NVFP4", "dynamic": True, "ignore_steps": [0]},
            runtime_lora_config={"path": "adapter.safetensors"},
        )


@pytest.mark.cpu_only
def test_attention_steps_do_not_require_linear_quantization_or_restrict_lora() -> None:
    args = VisualGenArgs(
        attention_config={"backend": "CUTEDSL", "quant_attention_config": {"ignore_steps": [0]}},
        runtime_lora_config={"path": "adapter.safetensors"},
    )
    if args.quant_config is not None:
        assert isinstance(args.quant_config, QuantConfig)
        assert args.quant_config.quant_algo is None
    assert args.attention_config.quant_attention_config.ignore_steps == [0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "pattern,matched",
    [
        ("blocks.1.attn1", True),
        ("blocks.1.*", True),
        ("transformer.blocks.1.attn1", True),
        ("blocks.1", True),
        ("blocks.1.attn1.*", True),
        (r"re:blocks\.1\.attn1$", True),
        ("blocks.10.*", False),
        ("blocks.1.attn2", False),
    ],
)
def test_attention_ignore_paths(pattern: str, matched: bool) -> None:
    recipe = QuantAttentionConfig(ignore=[pattern])
    assert is_quant_excluded(recipe, "transformer.blocks.1.attn1") == matched


@pytest.mark.cpu_only
@pytest.mark.parametrize("component", ["linear", "attention"])
def test_block_quant_ignore_routes(component: str) -> None:
    torch.manual_seed(42)
    model = ToyDiT(
        linear_ignore=("blocks.0.linear",) if component == "linear" else (),
        attention_ignore=("blocks.0.attention",) if component == "attention" else (),
        quantized_linear=component == "linear",
        quantized_attention=component == "attention",
    )
    with observe_quantization_paths(model) as trace:
        for step in range(2):
            trace.step = step
            model(torch.randn(1, 8, 128, dtype=torch.bfloat16))
    expected = {
        (step, f"blocks.{block}.{name}", kind): "quantized"
        if kind == component and block == 1
        else "bf16"
        for step in range(2)
        for block in range(2)
        for name, kind in (("linear", "linear"), ("attention", "attention"))
    }
    assert_quantization_routes(trace, expected)
    assert all("_unquantized_weight" not in block.linear._buffers for block in model.blocks)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("model_type", "attention_paths"),
    [
        pytest.param(GlmImageTransformer2DModel, ("transformer_blocks.{}.attn1",), id="glm-image"),
        pytest.param(
            HunyuanVideo15Transformer3DModel,
            ("transformer_blocks.{}.attn", "context_embedder.token_refiner.refiner_blocks.{}.attn"),
            id="hunyuan-video-1.5",
        ),
    ],
)
def test_model_attention_ignore_routes(monkeypatch, model_type, attention_paths) -> None:
    """Run layer 0 with the quantized recipe and layer 1 with the BF16 recipe."""
    monkeypatch.setattr(
        attention_backend_utils,
        "get_visual_gen_attention_backend",
        lambda *args: ToyAttentionBackend,
    )
    model = model_type(
        DiffusionModelConfig(
            component_name="transformer",
            device="cpu",
            pretrained_config=SimpleNamespace(
                num_attention_heads=1,
                attention_head_dim=128,
                num_layers=2,
                num_refiner_layers=2,
                image_embed_dim=128,
                text_embed_dim=128,
                text_embed_2_dim=128,
                prior_vq_quantizer_codebook_size=16,
            ),
            attention=AttentionConfig(
                backend="CUTEDSL",
                quant_attention_config=QuantAttentionConfig(
                    qk_dtype="nvfp4",
                    v_dtype="fp8",
                    ignore=[path.format(1) for path in attention_paths],
                ),
            ),
            attention_metadata_state={},
        )
    )
    inputs = torch.randn(
        1, 4, 128, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(42)
    )
    expected = {}
    with observe_quantization_paths(model) as trace:
        trace.step = 0
        for index, route in enumerate(("quantized", "bf16")):
            for path_template in attention_paths:
                path = path_template.format(index)
                attention = model.get_submodule(path)
                assert isinstance(attention, Attention)
                assert attention.layer_idx == index
                attention._attn_impl(inputs, inputs, inputs)
                expected[(0, path, "attention")] = route
    assert_quantization_routes(trace, expected)
