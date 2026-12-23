# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for FLUX transformer models.

Tests cover:
- Model structure and instantiation
- Forward pass sanity checks
- Numerical correctness vs HuggingFace
"""

import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.quantization.loader import DynamicLinearWeightLoader
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import AttentionConfig

# FLUX.1 dev config (12B params)
FLUX1_CONFIG = {
    "attention_head_dim": 128,
    "guidance_embeds": True,
    "in_channels": 64,
    "joint_attention_dim": 4096,
    "num_attention_heads": 24,
    "num_layers": 19,
    "num_single_layers": 38,
    "patch_size": 1,
    "pooled_projection_dim": 768,
    "torch_dtype": "bfloat16",
    "axes_dim": [16, 56, 56],
}

# FLUX.2 dev config (35B params)
FLUX2_CONFIG = {
    "attention_head_dim": 128,
    "guidance_embeds": False,
    "in_channels": 128,
    "joint_attention_dim": 4096,
    "num_attention_heads": 48,
    "num_layers": 8,
    "num_single_layers": 48,
    "patch_size": 1,
    "pooled_projection_dim": 768,
    "torch_dtype": "bfloat16",
    "axes_dim": [32, 32, 32, 32],
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("normalization_kind", ["zero", "single", "continuous", "layer"])
@pytest.mark.parametrize("first_sequence_length", [256, 3072])
@pytest.mark.parametrize("compile_blocks", [False, True], ids=["normalization", "block"])
def test_flux_adaptive_norm_is_stable_across_sequence_lengths(
    normalization_kind: str,
    first_sequence_length: int,
    compile_blocks: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from torch._inductor import config as inductor_config
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    from tensorrt_llm._torch.visual_gen.models.flux.pipeline_flux import FluxPipeline
    from tensorrt_llm._torch.visual_gen.models.flux.pipeline_flux2 import Flux2Pipeline
    from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import (
        AdaLayerNormContinuous,
        AdaLayerNormZero,
        AdaLayerNormZeroSingle,
        FluxTransformerBlock,
    )
    from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2 import (
        Flux2SingleTransformerBlock,
        Flux2TransformerBlock,
    )

    normalization_types = {
        "zero": AdaLayerNormZero,
        "single": AdaLayerNormZeroSingle,
        "continuous": AdaLayerNormContinuous,
    }
    compiled_normalization_runs: list[dict[str, Any]] = []
    original_bench = CachingAutotuner.bench
    original_run = CachingAutotuner.run
    first_size_hint = 1 << (first_sequence_length - 1).bit_length()

    def controlled_bench(
        autotuner: CachingAutotuner, launcher: Any, *args: Any, **kwargs: Any
    ) -> float:
        reduction_block = launcher.config.kwargs.get("R0_BLOCK")
        if "native_layer_norm" in autotuner.inductor_meta.get("kernel_name", ""):
            if reduction_block is not None:
                if autotuner.size_hints["x"] == first_size_hint:
                    return 1.0 / reduction_block
                return float(reduction_block)
        return original_bench(autotuner, launcher, *args, **kwargs)

    def record_run(autotuner: CachingAutotuner, *args: Any, **kwargs: Any) -> Any:
        result = original_run(autotuner, *args, **kwargs)
        if "native_layer_norm" in autotuner.inductor_meta.get("kernel_name", ""):
            compiled_normalization_runs.append(dict(autotuner.launchers[0].config.kwargs))
        return result

    monkeypatch.setattr(CachingAutotuner, "bench", controlled_bench)
    monkeypatch.setattr(CachingAutotuner, "run", record_run)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    torch._dynamo.reset()
    try:
        with (
            torch.random.fork_rng(devices=[torch.cuda.current_device()]),
            torch.inference_mode(),
            inductor_config.patch({"force_disable_caches": True}),
        ):
            generator = torch.Generator(device="cpu").manual_seed(1234)
            if normalization_kind == "layer":
                block_kwargs = dict(
                    dim=3072,
                    num_attention_heads=24,
                    attention_head_dim=128,
                    dtype=torch.bfloat16,
                    skip_create_weights=True,
                    config=DiffusionModelConfig(skip_create_weights_in_init=True),
                )
                flux1 = FluxTransformerBlock(**block_kwargs)
                flux2 = Flux2TransformerBlock(**block_kwargs)
                flux2_single = Flux2SingleTransformerBlock(**block_kwargs)
                normalizations = [
                    flux1.norm2,
                    flux1.norm2_context,
                    flux2.norm1,
                    flux2.norm1_context,
                    flux2_single.norm,
                ]
            else:
                normalizations = [
                    normalization_types[normalization_kind](
                        embedding_dim=3072, conditioning_embedding_dim=8, dtype=torch.bfloat16
                    )
                ]
            norms = torch.nn.ModuleList(normalizations).cuda().eval()
            for parameter in norms.parameters():
                parameter.copy_(
                    torch.randn(
                        parameter.shape, generator=generator, device="cpu", dtype=parameter.dtype
                    )
                    * 0.02
                )
            image_tokens = torch.randn(
                (1, first_sequence_length, 3072),
                generator=generator,
                device="cpu",
                dtype=torch.bfloat16,
            ).cuda()
            context_tokens = torch.randn(
                (1, 512, 3072), generator=generator, device="cpu", dtype=torch.bfloat16
            ).cuda()
            embedding = torch.randn(
                (1, 8), generator=generator, device="cpu", dtype=torch.bfloat16
            ).cuda()

            class NormalizationBlock(torch.nn.Module):
                def __init__(self, norms: torch.nn.ModuleList) -> None:
                    super().__init__()
                    self.norms = norms

                def forward(
                    self, hidden_states: torch.Tensor, emb: torch.Tensor
                ) -> tuple[torch.Tensor, ...]:
                    outputs = []
                    for norm in self.norms:
                        output = (
                            norm(hidden_states)
                            if normalization_kind == "layer"
                            else norm(hidden_states, emb)
                        )
                        outputs.append(output[0] if isinstance(output, tuple) else output)
                    return tuple(outputs)

            block = NormalizationBlock(norms)
            if compile_blocks:
                pipeline_type = (
                    Flux2Pipeline if normalization_kind in ("continuous", "layer") else FluxPipeline
                )
                pipeline = pipeline_type.__new__(pipeline_type)
                torch.nn.Module.__init__(pipeline)
                pipeline.pipeline_config = SimpleNamespace(
                    torch_compile=SimpleNamespace(enable_fullgraph=True)
                )
                pipeline.transformer = torch.nn.Module()
                pipeline.transformer.transformer_blocks = torch.nn.ModuleList(
                    [block, deepcopy(block)]
                )
                pipeline.torch_compile()
                block = pipeline.transformer.transformer_blocks[0]
            first_tensors = tuple(output.clone() for output in block(image_tokens, embedding))
            block(context_tokens, embedding)
            repeated_tensors = block(image_tokens, embedding)
            assert compiled_normalization_runs
            torch.testing.assert_close(first_tensors, repeated_tensors, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_flux_layer_norm_preserves_residual_contract() -> None:
    from tensorrt_llm._torch.modules.layer_norm import LayerNorm
    from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import _FluxLayerNorm

    generator = torch.Generator(device="cpu").manual_seed(1234)
    hidden_states = torch.randn((1, 2, 16), generator=generator, dtype=torch.bfloat16).cuda()
    residual = torch.randn((1, 2, 16), generator=generator, dtype=torch.bfloat16).cuda()
    torch._dynamo.reset()
    try:
        with torch.inference_mode():
            for residual_in_fp32 in (False, True):
                kwargs = dict(
                    hidden_size=16,
                    eps=1e-6,
                    dtype=torch.bfloat16,
                    device="cuda",
                    residual_in_fp32=residual_in_fp32,
                )
                reference = LayerNorm(**kwargs)
                normalization = _FluxLayerNorm(**kwargs)
                result = normalization(hidden_states)
                assert isinstance(result, torch.Tensor)
                torch.testing.assert_close(result, reference(hidden_states))
                for explicit_residual in (None, residual):
                    expected = reference(hidden_states, residual=explicit_residual)
                    result = normalization(hidden_states, explicit_residual)
                    assert isinstance(result, tuple)
                    torch.testing.assert_close(result, expected)
                    torch.testing.assert_close(
                        normalization(hidden_states=hidden_states, residual=explicit_residual),
                        expected,
                    )
    finally:
        torch._dynamo.reset()


def reduce_flux_config(mem_for_full_model: int, config_dict: dict):
    """Reduce model size if insufficient GPU memory."""
    _, total_mem = torch.cuda.mem_get_info()
    if total_mem < mem_for_full_model:
        model_fraction = total_mem / mem_for_full_model
        num_layers = max(1, int(config_dict["num_layers"] * model_fraction))
        num_single_layers = max(1, int(config_dict["num_single_layers"] * model_fraction))
        config_dict["num_layers"] = min(num_layers, 2)
        config_dict["num_single_layers"] = min(num_single_layers, 4)


def _make_fake_flux2_parallel_attn():
    from tensorrt_llm._torch.visual_gen.models.flux.attention import Flux2ParallelSelfAttention

    attn = Flux2ParallelSelfAttention.__new__(Flux2ParallelSelfAttention)
    gate_up_proj = SimpleNamespace(
        _weights_created=True,
        has_nvfp4=True,
        has_bias=False,
        out_features=256,
        use_cute_dsl_blockscaling_mm=True,
        input_scale=torch.ones(1),
        pre_quant_scale=None,
        force_dynamic_quantization=False,
    )
    down_proj = SimpleNamespace(
        _weights_created=True,
        has_nvfp4=True,
        in_features=128,
        input_scale=torch.ones(1),
        pre_quant_scale=None,
        force_dynamic_quantization=False,
    )
    # Flux now dispatches on Linear.can_use_cute_dsl_nvfp4_swiglu_blackwell(), the
    # same predicate that drives the gate/up interleave, so the stand-in has to
    # expose it. Mirror the predicate's dependence on use_cute_dsl_blockscaling_mm
    # to keep the guard tests below meaningful.
    gate_up_proj.can_use_cute_dsl_nvfp4_swiglu_blackwell = (
        lambda: gate_up_proj.use_cute_dsl_blockscaling_mm
    )
    attn.to_qkv_mlp_proj = SimpleNamespace(
        tp_size=2,
        qkv_proj=object(),
        mlp_proj=gate_up_proj,
    )
    attn.to_out = SimpleNamespace(mlp_proj=down_proj)
    return attn, gate_up_proj, down_proj


def test_flux2_single_stream_fp4out_guard_requires_compatible_packed_width(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.flux import attention as flux_attention

    monkeypatch.setattr(flux_attention.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(flux_attention, "is_sm_100f", lambda: True)
    attn, gate_up_proj, down_proj = _make_fake_flux2_parallel_attn()

    hidden_states = torch.empty(1, 128, 16)
    assert attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    down_proj.in_features = 64
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    gate_up_proj.out_features = 258
    down_proj.in_features = 129
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)


def test_flux2_single_stream_fp4out_guard_requires_static_nvfp4(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.flux import attention as flux_attention

    monkeypatch.setattr(flux_attention.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(flux_attention, "is_sm_100f", lambda: True)
    attn, gate_up_proj, down_proj = _make_fake_flux2_parallel_attn()
    hidden_states = torch.empty(1, 128, 16)

    gate_up_proj.has_nvfp4 = False
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    gate_up_proj.has_nvfp4 = True
    gate_up_proj.force_dynamic_quantization = True
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    gate_up_proj.force_dynamic_quantization = False
    gate_up_proj.pre_quant_scale = torch.ones(16)
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    gate_up_proj.pre_quant_scale = None
    gate_up_proj.input_scale = None
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    gate_up_proj.input_scale = torch.ones(1)
    down_proj.force_dynamic_quantization = True
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)

    down_proj.force_dynamic_quantization = False
    down_proj.input_scale = None
    assert not attn._can_project_hidden_mlp_with_fp4out(hidden_states)


def test_flux2_single_stream_cute_dsl_guard_requires_interleaved_weights(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.flux import attention as flux_attention

    monkeypatch.setattr(flux_attention.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(flux_attention, "is_sm_100f", lambda: True)
    attn, gate_up_proj, _ = _make_fake_flux2_parallel_attn()

    assert attn._can_project_hidden_mlp_with_cute_dsl()

    gate_up_proj.use_cute_dsl_blockscaling_mm = False
    assert not attn._can_project_hidden_mlp_with_cute_dsl()


def test_flux2_single_stream_cute_dsl_layout_requires_tensor_parallelism():
    from tensorrt_llm._torch.visual_gen.models.flux.attention import Flux2ParallelSelfAttention

    assert not Flux2ParallelSelfAttention._is_cute_dsl_swiglu_layout_compatible(
        tp_size=1,
        gate_up_out_features=256,
        down_in_features=128,
    )
    assert Flux2ParallelSelfAttention._is_cute_dsl_swiglu_layout_compatible(
        tp_size=2,
        gate_up_out_features=256,
        down_in_features=128,
    )


def test_flux2_joint_qkv_mlp_enables_cutedsl_for_mlp_only():
    from tensorrt_llm._torch.visual_gen.models.flux.joint_proj import FluxJointQKVMLPProj

    proj = FluxJointQKVMLPProj(
        in_dim=256,
        q_dim=256,
        kv_dim=256,
        mlp_dim=512,
        quant_config=QuantConfig(),
        skip_create_weights_in_init=True,
        use_cute_dsl_blockscaling_mm=True,
        mapping=Mapping(world_size=2, rank=0, tp_size=2),
        override_qkv_sharding={
            "q": (0, 128),
            "k": (0, 128),
            "v": (0, 128),
        },
    )

    assert not proj.qkv_proj.use_cute_dsl_blockscaling_mm
    assert proj.mlp_proj.use_cute_dsl_blockscaling_mm


def test_flux2_moe_swiglu_reorders_gate_up(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.flux.attention import Flux2ParallelSelfAttention

    attn = Flux2ParallelSelfAttention.__new__(Flux2ParallelSelfAttention)
    captured = {}

    def fake_quantize(x, *args):
        captured["input"] = x
        return torch.empty(x.shape[0], x.shape[1] // 4), torch.empty(1)

    class FakeProj:
        input_scale = torch.ones(1)

        def __call__(self, x):
            return torch.empty(1, 2, 4)

    attn.to_out = SimpleNamespace(mlp_proj=FakeProj())
    attn._combine_split_projection = lambda attn_out, mlp_out: mlp_out
    monkeypatch.setattr(torch.ops.trtllm, "moe_swiglu_nvfp4_quantize", fake_quantize)

    gate = torch.full((1, 2, 4), 1.0)
    up = torch.full((1, 2, 4), 2.0)
    attn._project_split_output_with_fp4_mlp(torch.empty(1), torch.cat((gate, up), dim=-1))

    expected = torch.cat((up, gate), dim=-1).reshape(2, 8)
    torch.testing.assert_close(captured["input"][:2], expected)


def _make_flux2_nvfp4_swiglu_test_modules(hidden_states):
    from tensorrt_llm._torch.modules.linear import (
        Linear,
        TensorParallelMode,
        WeightMode,
        WeightsLoadingConfig,
    )
    from tensorrt_llm._torch.visual_gen.models.flux.attention import Flux2ParallelSelfAttention

    mapping = Mapping(world_size=2, rank=0, tp_size=2)
    quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    config = DiffusionModelConfig(
        mapping=mapping,
        quant_config=quant_config,
        dynamic_weight_quant=True,
        attention=AttentionConfig(backend="VANILLA"),
    )
    attention = Flux2ParallelSelfAttention(
        hidden_size=256,
        num_attention_heads=2,
        head_dim=128,
        mlp_ratio=2.0,
        bias=False,
        config=config,
    ).cuda()
    gate_up_proj = attention.to_qkv_mlp_proj.mlp_proj
    down_proj = attention.to_out.mlp_proj

    reference_gate_up_proj = Linear(
        256,
        1024,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=quant_config,
        mapping=mapping,
        tensor_parallel_mode=TensorParallelMode.COLUMN,
        reduce_output=False,
        weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_GATE_UP_LINEAR),
        fused_weight_shard_indices_mapping={
            "gate": (0, 256),
            "up": (256, 256),
        },
        override_tp_sharding={
            "gate": (0, 256),
            "up": (0, 256),
        },
    ).cuda()

    torch.manual_seed(7)
    gate_weight = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    up_weight = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    down_weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.1

    input_scale = hidden_states.abs().max().float() / (448 * 6)
    local_gate = F.linear(hidden_states, gate_weight[:256])
    local_up = F.linear(hidden_states, up_weight[:256])
    down_input = F.silu(local_gate.float()) * local_up.float()
    down_input_scale = down_input.abs().max() / (448 * 6)

    loader = DynamicLinearWeightLoader(config)
    gate_up_weights = [
        {"weight": gate_weight, "input_scale": input_scale},
        {"weight": up_weight, "input_scale": input_scale},
    ]
    loader.load_linear_weights(gate_up_proj, "gate_up_proj", gate_up_weights)
    loader.load_linear_weights(reference_gate_up_proj, "gate_up_proj", gate_up_weights)
    loader.load_linear_weights(
        down_proj,
        "down_proj",
        [{"weight": down_weight, "input_scale": down_input_scale}],
    )
    for projection in (gate_up_proj, reference_gate_up_proj, down_proj):
        projection.post_load_weights()

    return attention, reference_gate_up_proj, down_proj


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="Real NVFP4 SwiGLU kernels require SM100 or SM103",
)
@pytest.mark.parametrize(
    "path,num_tokens",
    [
        ("cute_bf16_output", 64),
        ("cute_fp4_output", 128),
        ("moe_split_fallback", 128),
    ],
)
def test_flux2_nvfp4_swiglu_paths_match_eager(path, num_tokens):
    torch.manual_seed(5)
    hidden_states = torch.randn(1, num_tokens, 256, device="cuda", dtype=torch.bfloat16)
    attention, reference_gate_up_proj, down_proj = _make_flux2_nvfp4_swiglu_test_modules(
        hidden_states
    )

    gate_up_hidden = reference_gate_up_proj(hidden_states)
    gate, up = gate_up_hidden.chunk(2, dim=-1)
    eager_mlp = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    expected = down_proj(eager_mlp)

    if path == "moe_split_fallback":
        with mock.patch.object(
            attention,
            "_combine_split_projection",
            side_effect=lambda _attn, mlp: mlp,
        ):
            actual = attention._project_split_output_with_fp4_mlp(
                torch.empty(0, device="cuda"), gate_up_hidden
            )
    else:
        expect_fp4_output = path == "cute_fp4_output"
        assert attention._can_project_hidden_mlp_with_fp4out(hidden_states) is expect_fp4_output
        actual = attention._project_hidden_mlp_with_cute_dsl(hidden_states)

    cosine = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
    relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert cosine > 0.995
    assert relative_error < 0.12


def test_flux2_mlp_fp4_guard_requires_blackwell(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.flux import attention as flux_attention

    monkeypatch.setattr(flux_attention.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(flux_attention, "is_sm_100f", lambda: True)
    attn, _, _ = _make_fake_flux2_parallel_attn()
    assert attn._can_project_mlp_out_from_fp4()

    monkeypatch.setattr(flux_attention, "is_sm_100f", lambda: False)
    assert not attn._can_project_mlp_out_from_fp4()


def test_flux2_mlp_fp4_guard_requires_static_output_quant(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.flux import attention as flux_attention

    monkeypatch.setattr(flux_attention.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(flux_attention, "is_sm_100f", lambda: True)
    attn, _, down_proj = _make_fake_flux2_parallel_attn()

    assert attn._can_project_mlp_out_from_fp4()

    down_proj.input_scale = None
    assert not attn._can_project_mlp_out_from_fp4()

    down_proj.input_scale = torch.ones(1)
    down_proj.pre_quant_scale = torch.ones(128)
    assert not attn._can_project_mlp_out_from_fp4()

    down_proj.pre_quant_scale = None
    down_proj.force_dynamic_quantization = True
    assert not attn._can_project_mlp_out_from_fp4()


def _record_token_tags(tags: list[list[int]]) -> mock._patch:
    """Patch VANILLA to record the token tags of each call."""
    from tensorrt_llm._torch.visual_gen.attention.backends.vanilla import VanillaAttention

    forward = VanillaAttention.forward

    def record(
        self: VanillaAttention,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        token_tags = kwargs["token_tags"]
        assert isinstance(token_tags, torch.Tensor)
        tags.append(token_tags.tolist())
        return forward(self, q, k, v, **kwargs)

    return mock.patch.object(VanillaAttention, "forward", record)


class TestFluxTransformer(unittest.TestCase):
    """Unit tests for FLUX transformer models."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def _create_model_config(
        self, config_dict: dict, backend: str = "VANILLA"
    ) -> DiffusionModelConfig:
        """Create DiffusionModelConfig from config dict."""
        pretrained_config = SimpleNamespace(**config_dict)
        return DiffusionModelConfig(
            pretrained_config=pretrained_config,
            quant_config=QuantConfig(),
            mapping=Mapping(),
            attention=AttentionConfig(backend=backend),
            skip_create_weights_in_init=False,
        )

    @pytest.mark.cpu_only
    def test_step_invariant_embeddings_require_guidance_only_when_enabled(self):
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import (
            FluxTransformer2DModel,
        )

        config = dict(
            FLUX1_CONFIG,
            num_layers=0,
            num_single_layers=0,
            num_attention_heads=1,
            attention_head_dim=8,
            axes_dims_rope=[2, 2, 4],
            joint_attention_dim=8,
            pooled_projection_dim=8,
        )
        inputs = dict(
            encoder_hidden_states=torch.zeros(1, 1, 8),
            pooled_projections=torch.zeros(1, 8),
            txt_ids=torch.zeros(1, 3),
            img_ids=torch.zeros(1, 3),
            dtype=torch.float32,
        )
        model = FluxTransformer2DModel(self._create_model_config(config)).float()
        with pytest.raises(ValueError, match="guidance is required"):
            model._step_invariant_embeddings(guidance=None, **inputs)
        _, _, conditions = model._step_invariant_embeddings(guidance=torch.ones(1), **inputs)
        self.assertEqual(len(conditions), 2)

        config["guidance_embeds"] = False
        model = FluxTransformer2DModel(self._create_model_config(config)).float()
        _, _, conditions = model._step_invariant_embeddings(guidance=None, **inputs)
        self.assertEqual(len(conditions), 1)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_flux1_model_structure(self):
        """Test FLUX.1 model can be instantiated with correct structure."""
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import (
            FluxTransformer2DModel,
        )

        config = deepcopy(FLUX1_CONFIG)
        config["num_layers"] = 1
        config["num_single_layers"] = 1

        model_config = self._create_model_config(config)
        model = FluxTransformer2DModel(model_config).to(self.DEVICE)

        # Check model structure
        self.assertTrue(hasattr(model, "transformer_blocks"))
        self.assertTrue(hasattr(model, "single_transformer_blocks"))
        self.assertEqual(len(model.transformer_blocks), 1)
        self.assertEqual(len(model.single_transformer_blocks), 1)

        # Check key components
        self.assertTrue(hasattr(model, "x_embedder"))
        self.assertTrue(hasattr(model, "context_embedder"))
        self.assertTrue(hasattr(model, "time_text_embed"))
        self.assertTrue(hasattr(model, "pos_embed"))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_flux2_model_structure(self):
        """Test FLUX.2 model can be instantiated with correct structure."""
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2 import (
            Flux2Transformer2DModel,
        )

        config = deepcopy(FLUX2_CONFIG)
        config["num_layers"] = 1
        config["num_single_layers"] = 1

        model_config = self._create_model_config(config)
        model = Flux2Transformer2DModel(model_config).to(self.DEVICE)

        self.assertTrue(hasattr(model, "transformer_blocks"))
        self.assertTrue(hasattr(model, "single_transformer_blocks"))
        self.assertEqual(len(model.transformer_blocks), 1)
        self.assertEqual(len(model.single_transformer_blocks), 1)

    def test_flux2_dual_stream_ffn_enables_cutedsl_blockscaling(self):
        """FLUX.2 dual-stream FFNs should reach the fused NVFP4 SwiGLU path."""
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2 import (
            Flux2TransformerBlock,
        )

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch(
                "tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2.is_sm_100f",
                return_value=True,
            ),
        ):
            model_config = self._create_model_config(FLUX2_CONFIG)
            model_config.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
            model_config.skip_create_weights_in_init = True
            block = Flux2TransformerBlock(
                dim=16,
                num_attention_heads=2,
                attention_head_dim=8,
                mlp_ratio=2.0,
                config=model_config,
            )

        self.assertTrue(block.ff.use_cute_dsl_blockscaling_mm)
        self.assertTrue(block.ff_context.use_cute_dsl_blockscaling_mm)

    def test_flux2_dual_stream_ffn_disables_cutedsl_blockscaling_off_sm100f(self):
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2 import (
            Flux2TransformerBlock,
        )

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch(
                "tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2.is_sm_100f",
                return_value=False,
            ),
        ):
            model_config = self._create_model_config(FLUX2_CONFIG)
            model_config.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
            model_config.skip_create_weights_in_init = True
            block = Flux2TransformerBlock(
                dim=16,
                num_attention_heads=2,
                attention_head_dim=8,
                mlp_ratio=2.0,
                config=model_config,
            )

        self.assertFalse(block.ff.use_cute_dsl_blockscaling_mm)
        self.assertFalse(block.ff_context.use_cute_dsl_blockscaling_mm)

    def test_flux2_dual_stream_ffn_handles_missing_config(self):
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2 import (
            Flux2TransformerBlock,
        )

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch(
                "tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2.is_sm_100f",
                return_value=True,
            ),
            mock.patch(
                "tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2.FluxJointAttention",
                return_value=torch.nn.Identity(),
            ),
            mock.patch(
                "tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2.GatedMLP",
                side_effect=lambda **_: torch.nn.Identity(),
            ) as gated_mlp,
        ):
            Flux2TransformerBlock(
                dim=16,
                num_attention_heads=2,
                attention_head_dim=8,
                mlp_ratio=2.0,
                config=None,
                skip_create_weights=True,
            )

        self.assertEqual(gated_mlp.call_count, 2)
        for call in gated_mlp.call_args_list:
            self.assertFalse(call.kwargs["use_cute_dsl_blockscaling_mm"])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_flux1_forward_sanity(self):
        """Test FLUX.1 forward pass produces valid output."""
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import (
            FluxTransformer2DModel,
        )

        config = deepcopy(FLUX1_CONFIG)
        config["num_layers"] = 1
        config["num_single_layers"] = 1

        model_config = self._create_model_config(config)
        model = FluxTransformer2DModel(model_config).to(self.DEVICE, dtype=torch.bfloat16).eval()

        batch_size = 1
        height, width = 64, 64
        seq_len = (height // 2) * (width // 2)
        text_seq_len = 128

        hidden_states = torch.randn(
            batch_size, seq_len, config["in_channels"], device=self.DEVICE, dtype=torch.bfloat16
        )
        encoder_hidden_states = torch.randn(
            batch_size,
            text_seq_len,
            config["joint_attention_dim"],
            device=self.DEVICE,
            dtype=torch.bfloat16,
        )
        pooled_projections = torch.randn(
            batch_size, config["pooled_projection_dim"], device=self.DEVICE, dtype=torch.bfloat16
        )
        timestep = torch.tensor([500], device=self.DEVICE, dtype=torch.bfloat16)
        guidance = torch.tensor([3.5], device=self.DEVICE, dtype=torch.bfloat16)
        img_ids = torch.zeros(batch_size, seq_len, 3, device=self.DEVICE)
        txt_ids = torch.zeros(batch_size, text_seq_len, 3, device=self.DEVICE)

        tags = []
        with torch.no_grad(), _record_token_tags(tags):
            output = model(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                timestep=timestep,
                guidance=guidance,
                img_ids=img_ids,
                txt_ids=txt_ids,
            )
        # Each block attends over the text rows, then the image rows.
        self.assertEqual(tags, [[1] * text_seq_len + [0] * seq_len] * 2)

        # Model returns {"sample": tensor}
        if isinstance(output, dict):
            output = output["sample"]

        # Note: With random weights, NaN can occur. For unit tests, we only check shape.
        # Full numerical correctness is tested in TestFluxHuggingFaceComparison.
        self.assertEqual(output.shape, hidden_states.shape)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_flux2_forward_sanity(self):
        """Test FLUX.2 forward pass produces valid output."""
        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux2 import (
            Flux2Transformer2DModel,
        )

        config = deepcopy(FLUX2_CONFIG)
        config["num_layers"] = 1
        config["num_single_layers"] = 1

        model_config = self._create_model_config(config)
        model = Flux2Transformer2DModel(model_config).to(self.DEVICE, dtype=torch.bfloat16).eval()

        batch_size = 1
        height, width = 32, 32
        seq_len = (height // 2) * (width // 2)
        text_seq_len = 128

        hidden_states = torch.randn(
            batch_size, seq_len, config["in_channels"], device=self.DEVICE, dtype=torch.bfloat16
        )
        encoder_hidden_states = torch.randn(
            batch_size,
            text_seq_len,
            config["joint_attention_dim"],
            device=self.DEVICE,
            dtype=torch.bfloat16,
        )
        timestep = torch.tensor([500], device=self.DEVICE, dtype=torch.bfloat16)
        guidance = torch.tensor([3.5], device=self.DEVICE, dtype=torch.bfloat16)
        # FLUX.2 uses 4-axis RoPE
        img_ids = torch.zeros(seq_len, 4, device=self.DEVICE)
        txt_ids = torch.zeros(text_seq_len, 4, device=self.DEVICE)

        tags = []
        with torch.no_grad(), _record_token_tags(tags):
            output = model(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                guidance=guidance,
                img_ids=img_ids,
                txt_ids=txt_ids,
            )
        # Each block attends over the text rows, then the image rows.
        self.assertEqual(tags, [[1] * text_seq_len + [0] * seq_len] * 2)

        # Model returns {"sample": tensor}
        if isinstance(output, dict):
            output = output["sample"]

        # Note: With random weights, NaN can occur. For unit tests, we only check shape.
        # Full numerical correctness is tested in TestFluxHuggingFaceComparison.
        self.assertEqual(output.shape, hidden_states.shape)


class TestFluxHuggingFaceComparison(unittest.TestCase):
    """Test FLUX models match HuggingFace reference implementation."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def _create_model_config(
        self, config_dict: dict, backend: str = "VANILLA"
    ) -> DiffusionModelConfig:
        """Create DiffusionModelConfig from config dict."""
        pretrained_config = SimpleNamespace(**config_dict)
        return DiffusionModelConfig(
            pretrained_config=pretrained_config,
            quant_config=QuantConfig(),
            mapping=Mapping(),
            attention=AttentionConfig(backend=backend),
            skip_create_weights_in_init=False,
        )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_flux1_allclose_to_hf(self):
        """Test TRT-LLM FLUX.1 transformer matches HuggingFace output."""
        from diffusers.models.transformers.transformer_flux import (
            FluxTransformer2DModel as HFFluxTransformer2DModel,
        )

        from tensorrt_llm._torch.visual_gen.models.flux.transformer_flux import (
            FluxTransformer2DModel,
        )

        torch.manual_seed(42)

        config = deepcopy(FLUX1_CONFIG)
        config["num_layers"] = 1
        config["num_single_layers"] = 2

        dtype = torch.bfloat16

        # Create HuggingFace model with random weights
        hf_model = (
            HFFluxTransformer2DModel(
                patch_size=config["patch_size"],
                in_channels=config["in_channels"],
                num_layers=config["num_layers"],
                num_single_layers=config["num_single_layers"],
                attention_head_dim=config["attention_head_dim"],
                num_attention_heads=config["num_attention_heads"],
                joint_attention_dim=config["joint_attention_dim"],
                pooled_projection_dim=config["pooled_projection_dim"],
                guidance_embeds=config["guidance_embeds"],
            )
            .to(self.DEVICE, dtype=dtype)
            .eval()
        )

        # Create TRT-LLM model
        model_config = self._create_model_config(config)
        trtllm_model = FluxTransformer2DModel(model_config).to(self.DEVICE, dtype=dtype).eval()

        # Copy weights from HF to TRT-LLM
        hf_state_dict = hf_model.state_dict()
        trtllm_model.load_weights(hf_state_dict)

        # Create test inputs
        batch_size = 1
        height, width = 32, 32
        seq_len = (height // 2) * (width // 2)
        text_seq_len = 64

        generator = torch.Generator(device=self.DEVICE).manual_seed(42)
        hidden_states = torch.randn(
            batch_size,
            seq_len,
            config["in_channels"],
            generator=generator,
            device=self.DEVICE,
            dtype=dtype,
        )
        encoder_hidden_states = torch.randn(
            batch_size,
            text_seq_len,
            config["joint_attention_dim"],
            generator=generator,
            device=self.DEVICE,
            dtype=dtype,
        )
        pooled_projections = torch.randn(
            batch_size,
            config["pooled_projection_dim"],
            generator=generator,
            device=self.DEVICE,
            dtype=dtype,
        )
        timestep = torch.tensor([500.0], device=self.DEVICE, dtype=dtype)
        guidance = torch.tensor([3.5], device=self.DEVICE, dtype=dtype)
        img_ids = torch.zeros(batch_size, seq_len, 3, device=self.DEVICE)
        txt_ids = torch.zeros(batch_size, text_seq_len, 3, device=self.DEVICE)

        # Run both models
        with (
            torch.no_grad(),
            torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_math=True, enable_mem_efficient=False
            ),
        ):
            hf_output = hf_model(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                timestep=timestep / 1000,
                guidance=guidance,
                img_ids=img_ids,
                txt_ids=txt_ids,
                return_dict=False,
            )[0]

            trtllm_output = trtllm_model(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                timestep=timestep,
                guidance=guidance,
                img_ids=img_ids,
                txt_ids=txt_ids,
            )

        # Model returns {"sample": tensor}
        if isinstance(trtllm_output, dict):
            trtllm_output = trtllm_output["sample"]

        # Compare outputs
        hf_output = hf_output.float()
        trtllm_output = trtllm_output.float()

        cos_sim = F.cosine_similarity(
            hf_output.flatten().unsqueeze(0), trtllm_output.flatten().unsqueeze(0)
        ).item()

        max_diff = (hf_output - trtllm_output).abs().max().item()

        print("\n[FLUX.1 HF Comparison]")
        print(f"  Cosine similarity: {cos_sim:.6f}")
        print(f"  Max diff: {max_diff:.6f}")

        self.assertGreater(cos_sim, 0.99, f"Cosine similarity too low: {cos_sim}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
