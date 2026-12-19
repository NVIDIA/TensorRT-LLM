# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3AttentionRuntime,
    H3CudnnCache,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image import (
    MiniMaxH3ImagePipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image.packing import (
    generation_canvas,
    text_image_positions,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image.schedule import (
    ImagePDDSchedule,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image.transformer import (
    MiniMaxH3ImageTransformer2DModel,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantDispatcher,
    TransformerQuantSchedule,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig, LinearQuantConfig
from tensorrt_llm.visual_gen.params import VisualGenParams


@pytest.mark.parametrize(
    ("filename", "name"),
    [
        ("model_index.json", "MiniMaxH3ImagePipeline"),
        ("modular_model_index.json", "MiniMaxH3ImageModularPipeline"),
    ],
)
@pytest.mark.cpu_only
def test_minimax_h3_image_manifest(tmp_path, filename, name):
    (tmp_path / filename).write_text(json.dumps({"_class_name": name}))
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == name
    assert PIPELINE_REGISTRY[name].pipeline_cls is MiniMaxH3ImagePipeline
    entries = [e for e in PIPELINE_REGISTRY.values() if "MiniMaxAI/MiniMax-H3-Image" in e.hf_ids]
    assert len(entries) == 1
    assert entries[0].pipeline_cls is MiniMaxH3ImagePipeline


@pytest.mark.cpu_only
def test_minimax_h3_image_request_defaults():
    # Request metadata must be discoverable without allocating model weights.
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    defaults = pipeline.default_generation_params
    assert defaults["height"] == defaults["width"] == 2048
    assert defaults["num_frames"] == 1
    assert defaults["num_inference_steps"] == 6
    assert defaults["guidance_scale"] == 1.0
    assert defaults["max_sequence_length"] == 4096
    specs = pipeline.extra_param_specs
    assert set(specs) == {"min_generation_area"}
    area = specs["min_generation_area"]
    assert area.type == "int"
    assert area.default == 2048**2
    assert area.range == (1024, 4096**2)


# Fixed sigma knots from the released image checkpoint.
_SAMPLE_SIGMAS = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]


@pytest.mark.cpu_only
def test_minimax_h3_image_schedule():
    schedule = ImagePDDSchedule(torch.device("cpu"))
    sigmas = torch.tensor(_SAMPLE_SIGMAS, dtype=torch.float32)
    torch.testing.assert_close(schedule.sigmas, sigmas, rtol=0, atol=0)
    x = torch.tensor([[-1, 2], [3, -4]], dtype=torch.bfloat16)
    direction = torch.tensor([[0.5, -0.25], [-0.75, 2]], dtype=torch.bfloat16)
    for i in range(6):
        v = direction * (i + 1)
        expected = x.float() + (sigmas[i] - sigmas[i + 1]) * v.float()
        x = schedule.step(i, x, v)
        torch.testing.assert_close(x, expected, rtol=0, atol=0)
    for index in (-1, 6):
        with pytest.raises(ValueError, match="PDD head"):
            schedule.step(index, x, x)
    with pytest.raises(ValueError, match="velocity row"):
        schedule.step(0, x, x[:1])


@pytest.mark.cpu_only
def test_minimax_h3_image_canvas():
    assert generation_canvas(512, 1024, 1024) == (512, 1024)
    assert generation_canvas(512, 512, 2048**2) == (2048, 2048)
    with pytest.raises(ValueError, match="min_generation_area"):
        generation_canvas(512, 512, 0)
    assert generation_canvas(4096, 4096, 1024) == (4096, 4096)
    with pytest.raises(ValueError, match="Requested image"):
        generation_canvas(16384, 16384, 1024)
    with pytest.raises(ValueError, match="Aligned image"):
        generation_canvas(1, 131072, 2048**2)


@pytest.mark.cpu_only
def test_minimax_h3_image_packed_positions():
    # A 1x4 grid spans 1/2 unit vertically and 2 units horizontally,
    # anchored on the text length on the temporal RoPE axis.
    positions = text_image_positions(2, 1, 4, torch.device("cpu"))
    expected = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [2, 8, -16], [2, 8, 0], [2, 8, 16], [2, 8, 32]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(positions, expected, atol=0, rtol=0)


def _image_config(**overrides):
    architecture = dict(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        ffn_dim=64,
        num_layers=1,
        num_refiner_layers=1,
        in_channels=2,
        patch_size=(1, 2, 2),
        text_dim=8,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
        num_pdd_heads=6,
    )
    return DiffusionModelConfig(
        pretrained_config=SimpleNamespace(**(architecture | overrides)),
        attention=AttentionConfig(backend="VANILLA"),
    )


@pytest.mark.parametrize("override", [{"num_pdd_heads": 5}, {"patch_size": (1, 1, 1)}])
@pytest.mark.cpu_only
def test_image_transformer_rejects_incompatible_checkpoint(override):
    with pytest.raises(ValueError, match="six-head.*1x2x2"):
        MiniMaxH3ImageTransformer2DModel(_image_config(**override))


@pytest.mark.parametrize("algo", [QuantAlgo.FP8, QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4])
@pytest.mark.cpu_only
def test_image_transformer_dynamic_quantization(algo):
    config = _image_config(
        hidden_size=128,
        ffn_dim=256,
        time_embed_dim=128,
        num_attention_heads=1,
        attention_head_dim=128,
    ).model_copy(
        update=dict(
            quant_config=QuantConfig(
                quant_algo=algo,
                group_size=16 if algo == QuantAlgo.NVFP4 else 128,
                exclude_modules=["norm_out.linear"],
            ),
            dynamic_weight_quant=True,
            force_dynamic_quantization=algo == QuantAlgo.NVFP4,
        )
    )
    model = MiniMaxH3ImageTransformer2DModel(config)
    qkv = model.transformer_blocks[0].attn.qkv_proj
    assert qkv.quant_config.quant_algo == algo
    assert qkv.weight.dtype == (torch.uint8 if algo == QuantAlgo.NVFP4 else torch.float8_e4m3fn)
    assert not model.norm_out.linear.has_any_quant
    assert model.norm_out.linear.weight.dtype == config.torch_dtype
    assert model.proj_in.weight.dtype == torch.float32
    assert all(head.weight.dtype == torch.float32 for head in model.pdd_proj_out)
    assert model.time_embedder.linear_1.weight.dtype == torch.float32
    assert model.context_embedder.weight.dtype == config.torch_dtype


@pytest.mark.parametrize("algo", [QuantAlgo.FP8, QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4])
@pytest.mark.cpu_only
def test_image_transformer_rejects_static_quantization(algo):
    config = _image_config().model_copy(update=dict(quant_config=QuantConfig(quant_algo=algo)))
    with pytest.raises(ValueError, match="dynamically quantized"):
        MiniMaxH3ImageTransformer2DModel(config)


@pytest.mark.cpu_only
def test_image_transformer_nvfp4_requires_dynamic_activation_scales():
    config = _image_config().model_copy(
        update=dict(
            quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
            dynamic_weight_quant=True,
        )
    )
    with pytest.raises(ValueError, match="force_dynamic_quantization=True"):
        MiniMaxH3ImageTransformer2DModel(config)


@pytest.mark.cpu_only
@torch.inference_mode()
def test_image_transformer_loads_all_pdd_heads():
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import (
        Linear,
    )

    source = MiniMaxH3ImageTransformer2DModel(_image_config())
    weights = {}
    for name, module in source.named_modules():
        for field, parameter in module.named_parameters(recurse=False):
            parameter.copy_(torch.randn_like(parameter))
            fused = getattr(module, "fused_weight_shard_indices_mapping", None)
            if isinstance(module, Linear) and fused and field == "weight":
                for label, (start, length) in fused.items():
                    prefix = name.rpartition(".")[0]
                    key = "to_" + label if label in ("q", "k", "v") else label
                    weights[f"{prefix}.{key}.{field}"] = parameter[start : start + length].clone()
            else:
                weights[f"{name}.{field}"] = parameter.clone()
    target = MiniMaxH3ImageTransformer2DModel(_image_config())
    target.load_weights(weights)
    for name, parameter in source.named_parameters():
        torch.testing.assert_close(dict(target.named_parameters())[name], parameter, atol=0, rtol=0)
    del weights["pdd_proj_out.5.weight"]
    with pytest.raises(ValueError, match="pdd_proj_out.5.weight"):
        target.load_weights(weights)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TRTLLM RMSNorm requires CUDA")
@torch.inference_mode()
def test_image_transformer_packed_forward_selects_one_head():
    model = MiniMaxH3ImageTransformer2DModel(_image_config()).to("cuda").eval()
    rng = torch.Generator(device="cpu").manual_seed(23)
    # TRTLLM Linears are storage for checkpoint tensors and need explicit weights.
    for name, param in model.named_parameters():
        if "norm" in name and param.ndim == 1 and name.endswith("weight"):
            param.fill_(1)
        else:
            param.copy_(torch.randn(param.shape, generator=rng) * 0.05)
    # Keep the projection nonconstant across rows, but make the selected head
    # observable: identical W on every head, with b_i = i.
    for i, head in enumerate(model.pdd_proj_out):
        if i:
            head.weight.copy_(model.pdd_proj_out[0].weight)
        head.bias.fill_(i)
    model.post_load_weights()
    rows = torch.randn(1, 4, 8, generator=rng).cuda()
    text = torch.randn(1, 2, 8, generator=rng).cuda()
    coords = text_image_positions(2, 2, 2, rows.device)
    context = model.prepare_static_context(text, coords)
    assert context.text_embeds.shape == (1, 2, 32)
    assert context.sequence_length == 6
    sigma = rows.new_tensor(0.75)
    base = model(rows, sigma, context, 0)
    assert base.dtype == torch.float32 and base.shape == rows.shape
    assert base.isfinite().all() and not torch.equal(base[:, 0], base[:, 1])
    for i in range(1, 6):
        torch.testing.assert_close(model(rows, sigma, context, i), base + i)
    captured = []
    handle = model.transformer_blocks[0].register_forward_pre_hook(
        lambda module, args: captured.append((args[1].clone(), args[2].clone()))
    )
    try:
        for value in (0.25, 0.75):
            model(rows, rows.new_tensor(value), context, 0)
    finally:
        handle.remove()
    for value, (embedding, tags) in zip((0.25, 0.75), captured):
        frequencies = torch.tensor([1, 0.1, 0.01, 0.001], device=rows.device)
        angles = (1 - value) * frequencies
        expected = model.time_embedder(torch.cat((angles.cos(), angles.sin()))[None])
        torch.testing.assert_close(embedding, expected)
        torch.testing.assert_close(tags, torch.tensor([1, 1, 0, 0, 0, 0], device=rows.device))
    assert not torch.equal(captured[0][0], captured[1][0])
    with pytest.raises(ValueError, match="PDD head"):
        model(rows, sigma, context, 6)
    with pytest.raises(ValueError, match="one noise level"):
        model(rows, sigma.expand(2), context, 0)
    with pytest.raises(ValueError, match="RoPE coordinates"):
        model(rows[:, :1], sigma, context, 0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_frames": 2}, "single image"),
        ({"num_images_per_prompt": 2}, "single image"),
        ({"num_inference_steps": 30}, "exactly six"),
        ({"guidance_scale": 7.5}, "CFG"),
        ({"negative_prompt": "blur"}, "CFG"),
        ({"image_reference": {"format": "bytes", "content": b"unused"}}, "text-to-image"),
    ],
)
@pytest.mark.cpu_only
def test_image_pipeline_rejects_unsupported_request(overrides, message):
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    params = VisualGenParams(**(pipeline.default_generation_params | overrides))
    with pytest.raises(ValueError, match=message):
        pipeline.prepare_request(SimpleNamespace(prompt="a red cube", params=params))


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        ([], "exactly one prompt"),
        (["red", "blue"], "exactly one prompt"),
        ("", "nonempty prompt string"),
        ([""], "nonempty prompt string"),
        ([None], "nonempty prompt string"),
        ([7], "nonempty prompt string"),
        (None, "nonempty prompt string"),
    ],
)
@pytest.mark.cpu_only
def test_image_pipeline_rejects_invalid_prompt(prompt, message):
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    params = VisualGenParams(**pipeline.default_generation_params)
    with pytest.raises(ValueError, match=message):
        pipeline.infer(SimpleNamespace(prompt=prompt, params=params))


@pytest.mark.parametrize("prompt", ["a red cube", ["a red cube"]], ids=["scalar", "singleton"])
@pytest.mark.cpu_only
def test_image_pipeline_six_step_latent_update(prompt):
    # Exercise infer, including seed/patch ordering, all six velocity updates,
    # RGB truncation and output sizing. Learned components are test doubles.
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    pipeline._is_warmup = True  # skip the request profiler in this unit test
    pipeline.scheduler = ImagePDDSchedule(pipeline.device)
    pipeline.tokenizer = Mock(return_value={"input_ids": [3, 5, 8]})
    pipeline.text_encoder = Mock(spec=["encode"])
    pipeline.text_encoder.encode.return_value = torch.zeros(1, 2, 8)
    pipeline.transformer = Mock(spec=["config", "prepare_static_context"])
    pipeline.transformer.config = SimpleNamespace(in_channels=2)
    pipeline.transformer.side_effect = lambda rows, **kw: torch.full_like(
        rows, kw["pdd_step_index"]
    )
    # Normalized zero maps to ImageNet RGB means, truncated (not rounded).
    pipeline.vae = Mock(return_value=torch.zeros(1, 3, 32, 64))
    params = VisualGenParams(
        height=31,
        width=61,
        num_inference_steps=6,
        max_sequence_length=2,
        extra_params={"min_generation_area": 1024},
        seed=7,
    )
    output = pipeline.infer(SimpleNamespace(prompt=prompt, params=params))
    pipeline.tokenizer.assert_called_once_with("a red cube", add_special_tokens=False)
    torch.testing.assert_close(pipeline.text_encoder.encode.call_args.args[0], torch.tensor([3, 5]))
    expected = torch.randn(1, 2, 2, 4, generator=torch.Generator().manual_seed(7))
    calls = pipeline.transformer.call_args_list
    assert len(calls) == 6
    for i, call in enumerate(calls):
        assert call.kwargs["pdd_step_index"] == i
        assert call.kwargs["timestep"] == pipeline.scheduler.sigmas[i]
        assert (
            call.kwargs["static_context"]
            is pipeline.transformer.prepare_static_context.return_value
        )
        rows = expected.reshape(1, 2, 1, 2, 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, 2, 8)
        torch.testing.assert_close(call.args[0], rows)
        expected = expected + i * (pipeline.scheduler.sigmas[i] - pipeline.scheduler.sigmas[i + 1])
    torch.testing.assert_close(pipeline.vae.call_args.args[0], expected)
    assert output.image.shape == (1, 31, 61, 3) and output.image.dtype == torch.uint8
    rgb = torch.tensor([123, 116, 103], dtype=torch.uint8)
    torch.testing.assert_close(output.image, rgb.expand_as(output.image))


@pytest.mark.cpu_only
@pytest.mark.parametrize("converted", [False, True])
def test_image_pipeline_selects_converted_config(tmp_path, monkeypatch, converted):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image import (
        pipeline as impl,
    )

    cfg = {"_class_name": "MiniMaxH3ImageTransformer2DModel", "hidden_size": 123}
    (tmp_path / "transformer_diffusers").mkdir()
    (tmp_path / "transformer_diffusers/config.json").write_text(json.dumps(cfg))
    raw = SimpleNamespace(**cfg) if converted else SimpleNamespace(_name_or_path=str(tmp_path))
    config = DiffusionPipelineConfig(
        model_configs={"transformer": _image_config().model_copy(update={"pretrained_config": raw})}
    )
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = config
    pipeline.attention_runtime = H3AttentionRuntime()
    constructor = Mock(return_value=torch.nn.Identity())
    monkeypatch.setattr(impl, "MiniMaxH3ImageTransformer2DModel", constructor)
    pipeline._init_transformer()
    assert constructor.call_args.kwargs["attention_runtime"] is pipeline.attention_runtime
    actual = constructor.call_args.args[0].pretrained_config
    assert actual.hidden_size == 123
    assert actual._class_name == cfg["_class_name"]
    if converted:
        assert actual is raw


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cuda_graph", SimpleNamespace(enable=True), "cuda_graph_config"),
        ("cache", object(), "cache_config"),
        ("cpu_offload_config", SimpleNamespace(enable=True), "cpu_offload_config"),
        ("visual_gen_mapping", SimpleNamespace(world_size=2), "single GPU"),
        ("attention", SimpleNamespace(quant_attention_config=object()), "quant_attention_config"),
    ],
)
def test_image_pipeline_rejects_unsupported_configuration(field, value, message):
    config = DiffusionPipelineConfig().model_copy(update={field: value})
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = config
    with pytest.raises(ValueError, match=message):
        pipeline._init_transformer()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("backend", "capability", "accepted"),
    [
        ("TRTLLM", (10, 0), True),
        ("TRTLLM", (10, 3), True),
        ("TRTLLM", (9, 0), False),
        ("VANILLA", None, True),
    ],
)
def test_image_pipeline_attention_architecture_gate(monkeypatch, backend, capability, accepted):
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_image import (
        pipeline as impl,
    )

    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.attention_runtime = H3AttentionRuntime()
    pipeline.pipeline_config = DiffusionPipelineConfig(
        attention=AttentionConfig(backend=backend),
        model_configs={
            "transformer": _image_config(_class_name="MiniMaxH3ImageTransformer2DModel")
        },
    )
    query = Mock(return_value=capability)
    if backend == "VANILLA":
        query.side_effect = AssertionError("VANILLA must not query CUDA capability")
    monkeypatch.setattr(torch.cuda, "get_device_capability", query)
    constructor = Mock(return_value=torch.nn.Identity())
    monkeypatch.setattr(impl, "MiniMaxH3ImageTransformer2DModel", constructor)
    if accepted:
        pipeline._init_transformer()
        constructor.assert_called_once()
    else:
        with pytest.raises(NotImplementedError, match="SM100 or SM103"):
            pipeline._init_transformer()
        constructor.assert_not_called()
    assert query.call_count == (1 if backend == "TRTLLM" else 0)


@pytest.mark.cpu_only
def test_image_pipeline_shares_attention_runtime_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quant = LinearQuantConfig(quant_algo=QuantAlgo.FP8, ignore_steps=[0])
    model = _image_config(_class_name="MiniMaxH3ImageTransformer2DModel", num_layers=2)
    model = model.model_copy(
        update={
            "attention": AttentionConfig(backend="CUDNN"),
            "quant_config": quant,
            "dynamic_weight_quant": True,
            "skip_create_weights_in_init": True,
        }
    )
    pipeline = MiniMaxH3ImagePipeline(
        DiffusionPipelineConfig(
            model_configs={"transformer": model},
            attention=model.attention,
            quant_config=quant,
            dynamic_weight_quant=True,
            device="cpu",
            skip_create_weights_in_init=True,
        )
    )
    runtime = pipeline.attention_runtime
    variants = [variant for _, variant in pipeline.transformer_quant_models()]
    assert len(variants) == 2
    for variant in variants:
        assert variant.attention_runtime is runtime
        blocks = [*variant.token_refiner.refiner_blocks, *variant.transformer_blocks]
        assert all(block.attn.attn.runtime is runtime for block in blocks)
    cache = runtime.find_resource(H3CudnnCache)
    assert cache is not None
    cache.graphs[("test",)] = object()
    events: list[str] = []
    cleanup = runtime.cleanup

    def release() -> None:
        events.append("attention")
        cleanup()

    runtime.cleanup = release
    pipeline._profiler = SimpleNamespace(close_window=lambda: events.append("profiler"))
    pipeline.offloader = SimpleNamespace(cleanup=lambda: events.append("offloader"))
    pipeline._cuda_graph_runners = {
        "transformer": SimpleNamespace(
            _get_pool=lambda: None, clear=lambda: events.append("graphs")
        )
    }
    pipeline._device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("synchronize"))
    pipeline.cleanup()
    assert events == ["profiler", "offloader", "graphs", "synchronize", "attention"]
    assert not cache.graphs


@pytest.mark.cpu_only
def test_image_rope_survives_meta_materialization(monkeypatch):
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import (
        Linear,
    )
    from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader

    with MetaInitMode():
        model = MiniMaxH3ImageTransformer2DModel(_image_config())
    rope = model.rope
    assert rope.inv_freq.device.type == "cpu"
    expected = rope.inv_freq.clone()
    loader = PipelineLoader.__new__(PipelineLoader)
    loader.device = torch.device("cpu")
    loader._materialize_meta_tensors(model)
    # This test isolates non-checkpoint buffers from Linear's weight repacking.
    monkeypatch.setattr(Linear, "post_load_weights", lambda self: None)
    model.post_load_weights()
    assert model.rope is rope
    torch.testing.assert_close(model.rope.inv_freq, expected, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_image_pipeline_warmup_and_null_area(monkeypatch):
    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig()
    pipeline.forward = Mock()
    params = VisualGenParams(
        **pipeline.default_generation_params, extra_params={"min_generation_area": None}
    )
    req = SimpleNamespace(prompt="a red cube", params=params)
    pipeline.infer(req)
    assert pipeline.forward.call_args.args[4] == 2048**2
    assert pipeline.request_warmup_cache_key(req) == pipeline.warmup_cache_key(2048, 2048)
    shapes, steps = pipeline.resolve_warmup_plan()
    assert shapes == [(2048, 2048, 1)] and steps == 6
    pipeline.forward.reset_mock()
    pipeline._run_warmup(2048, 2048, 1, steps)
    assert pipeline.forward.call_count == 2
    assert len(pipeline.forward.call_args_list[0].args[0]) < len(
        pipeline.forward.call_args_list[1].args[0]
    )
    assert pipeline.classify_request_failure(ValueError("unsupported request")) == "client"


@pytest.mark.cpu_only
def test_image_pipeline_ignore_steps_uses_matching_static_context():
    class Transformer(torch.nn.Module):
        def __init__(self, label):
            super().__init__()
            self.label = label
            self.config = SimpleNamespace(in_channels=2)
            self.steps = []

        def prepare_static_context(self, **kwargs):
            return self.label

        def forward(self, rows, *, timestep, static_context, pdd_step_index):
            assert static_context == self.label
            self.steps.append(pdd_step_index)
            return torch.zeros_like(rows)

    pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cpu")
    pipeline._is_warmup = True
    pipeline.scheduler = ImagePDDSchedule(pipeline.device)
    pipeline.tokenizer = Mock(return_value={"input_ids": [3]})
    pipeline.text_encoder = Mock()
    pipeline.text_encoder.encode.return_value = torch.zeros(1, 1, 8)
    pipeline.vae = Mock(return_value=torch.zeros(1, 3, 32, 32))
    dispatcher = TransformerQuantDispatcher(TransformerQuantSchedule(linear=frozenset({0, 2})))
    quantized, bf16 = Transformer("quantized"), Transformer("bf16")
    dispatcher.add(False, quantized)
    dispatcher.add(True, bf16)
    pipeline._transformer_quant_dispatchers = {"transformer": dispatcher}
    pipeline.transformer = quantized
    pipeline.forward("a red cube", 32, 32, 42, min_generation_area=1024)
    assert bf16.steps == [0, 2]
    assert quantized.steps == [1, 3, 4, 5]
