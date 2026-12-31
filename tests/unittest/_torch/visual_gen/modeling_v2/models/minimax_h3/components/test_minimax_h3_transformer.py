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

"""Focused architecture tests for the MiniMax-H3 transformer."""

import weakref
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel as HFMiniMaxH3Transformer3DModel,
)

from tensorrt_llm._torch.visual_gen.cache.seacache import SeaCacheController
from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    DiffusionPipelineConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
    deco_attention as deco_catalog,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    attention as attention_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    linear_strategies,
    projection_weights,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    mlp as gated_mlp_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    transformer as h3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    QKVMode,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3BlockSparseAttention,
    H3DeCoAttention,
    H3PaddingDelivery,
    H3PrimsRoutedAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    H3UlyssesAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    ffn_swiglu as ffn_swiglu_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.weights import (
    remap_feed_forward_weights,
)
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    DeCoQuantAttentionConfig,
    ParallelConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

try:
    from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import _flash_attn_fwd

    FA4_AVAILABLE = _flash_attn_fwd is not None
except ImportError:
    FA4_AVAILABLE = False


# The transformer's forward pass runs TRT-LLM modules that dispatch to CUDA-only
# kernels (notably RMSNorm -> flashinfer_rmsnorm), so any test that actually calls
# forward has to run on a GPU.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="MiniMax-H3 forward uses CUDA-only TRT-LLM kernels",
)


_TINY_CONFIG: dict[str, object] = {
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "hidden_size": 12,
    "num_layers": 0,
    "num_refiner_layers": 0,
    "ffn_dim": 16,
    "in_channels": 2,
    "audio_in_channels": 3,
    "patch_size": (1, 1, 1),
    "text_dim": 5,
    "freq_dim": 8,
    "time_embed_hidden_dim": 12,
    "time_embed_dim": 6,
    "rope_freq_dim": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
}


def _make_model_config(
    *,
    omitted_fields: tuple[str, ...] = (),
    quant_config: QuantConfig | None = None,
    dynamic_weight_quant: bool = False,
    force_dynamic_quantization: bool = False,
    **overrides: object,
) -> DiffusionModelConfig:
    pretrained_config_dict = _TINY_CONFIG | overrides
    for field in omitted_fields:
        del pretrained_config_dict[field]
    pretrained_config = SimpleNamespace(**pretrained_config_dict)
    return DiffusionModelConfig(
        pretrained_config=pretrained_config,
        quant_config=quant_config or QuantConfig(),
        dynamic_weight_quant=dynamic_weight_quant,
        force_dynamic_quantization=force_dynamic_quantization,
        mapping=Mapping(),
        attention=AttentionConfig(backend="VANILLA"),
    )


@pytest.mark.cpu_only
def test_h3_constructs_with_pipeline_owned_token_tp() -> None:
    config = _make_model_config()
    config.parallel = ParallelConfig(tp_size=2, tp_layout="token_sharded")
    tp = SimpleNamespace(tp_size=2, tp_rank=0, group=object(), row_align=1)
    model = h3.MiniMaxH3Transformer3DModel(config, token_tp=tp)
    assert model.sharder.token_tp is tp
    assert model.token_refiner.sharder.token_tp is tp


@pytest.mark.cpu_only
@pytest.mark.parametrize("plan", [None, "auto"])
def test_pipeline_passes_runtime_to_h3_attention_without_changing_metadata(
    monkeypatch: pytest.MonkeyPatch, plan: str | None
) -> None:
    parallel = ParallelConfig(ulysses_size=2, ulysses_head_plan=plan)
    model_config = _make_model_config(num_layers=1, num_refiner_layers=1)
    model_config.parallel = parallel
    model_config.attention_metadata_state = {"h3_ulysses_streams": {}}
    pipeline_config = DiffusionPipelineConfig(
        device="cpu",
        cuda_graph={"enable": False},
        parallel=parallel,
        attention=model_config.attention,
        model_configs={"transformer": model_config},
    )
    metadata = pipeline_config.primary_model_config.attention_metadata_state
    runtimes = []

    def capture_runtime(inner: object, **kwargs: object) -> object:
        runtimes.append(kwargs["runtime"])
        return inner

    monkeypatch.setattr(attention_module, "wrap_parallel_attention", capture_runtime)
    pipeline = MiniMaxH3Pipeline(pipeline_config)

    assert len(runtimes) == 2  # Text refiner and trunk each construct one attention layer.
    assert all(runtime is pipeline.attention_runtime for runtime in runtimes)
    assert pipeline.attention_runtime.ulysses_ce_context is pipeline._ulysses_ce_context
    assert (pipeline._ulysses_ce_context is not None) == (plan is not None)
    assert pipeline.transformer.model_config.attention_metadata_state is metadata
    assert pipeline.pipeline_config.primary_model_config.attention_metadata_state is metadata
    assert metadata == {"h3_ulysses_streams": {}}


@pytest.mark.cpu_only
def test_pipeline_dense_cutedsl_ulysses_reaches_h3_dit_attn_cute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MiniMaxH3Pipeline wires dense CUTEDSL + Ulysses through HOST_PREFIX to h3_dit_attn_cute."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
        flash_attention_4 as fa4_catalog_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3CuteFMHAAttention,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.dit_attn_cute import (
        H3DitAttnCuteCache,
    )

    parallel = ParallelConfig(ulysses_size=2, ulysses_head_plan="auto")
    model_config = _make_model_config(
        num_layers=1,
        num_refiner_layers=1,
        num_attention_heads=2,
        attention_head_dim=128,
        hidden_size=256,
        ffn_dim=256,
    )
    model_config.attention = AttentionConfig(backend="CUTEDSL")
    model_config.parallel = parallel
    model_config.visual_gen_mapping = SimpleNamespace(
        world_size=2,
        tp_size=1,
        cfg_size=1,
        cp_size=1,
        ring_size=1,
        attn2d_row_size=1,
        attn2d_col_size=1,
        ulysses_size=2,
        seq_size=2,
        seq_rank=0,
        seq_group=lambda: object(),
    )
    pipeline_config = DiffusionPipelineConfig(
        device="cpu",
        cuda_graph={"enable": False},
        parallel=parallel,
        visual_gen_mapping=model_config.visual_gen_mapping,
        attention=model_config.attention,
        model_configs={"transformer": model_config},
    )
    wrapped_inners: list[H3CuteFMHAAttention] = []
    runtimes: list[object] = []

    class _PassthroughUlysses(nn.Module):
        def __init__(self, inner: H3CuteFMHAAttention) -> None:
            super().__init__()
            self.inner = inner
            self.heads_first = inner.heads_first

        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object
        ) -> torch.Tensor:
            return self.inner.forward(q, k, v, **kwargs)

    def _capture_wrap(inner: object, **kwargs: object) -> nn.Module:
        assert isinstance(inner, H3CuteFMHAAttention) and inner.is_dense
        runtimes.append(kwargs["runtime"])
        wrapped_inners.append(inner)
        return _PassthroughUlysses(inner)

    monkeypatch.setattr(attention_module, "wrap_parallel_attention", _capture_wrap)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pipeline = MiniMaxH3Pipeline(pipeline_config)

    assert len(wrapped_inners) == 2
    assert all(rt is pipeline.attention_runtime for rt in runtimes)
    assert pipeline.transformer._padding_delivery is H3PaddingDelivery.HOST_PREFIX
    assert pipeline.transformer.token_refiner._padding_delivery is H3PaddingDelivery.HOST_PREFIX

    dispatched: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.dit_attn_cute.run_dit_attn_cute",
        lambda q_, k_, v_, o_, **_kw: (
            dispatched.append((tuple(q_.shape), tuple(k_.shape))),
            o_.copy_(q_),
        )[1],
    )
    monkeypatch.setattr(fa4_catalog_mod.flash_attention_4, "split_key_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=148),
    )
    trunk_adapter = pipeline.transformer.transformer_blocks[0].attn.attn.inner
    monkeypatch.setattr(trunk_adapter, "_dit_attn_available", lambda _dev: True)

    class _FakeCuda(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    qkv = torch.randn((1, 10240, 256), dtype=torch.bfloat16).as_subclass(_FakeCuda)
    out = pipeline.transformer.transformer_blocks[0].attn._attn_impl(
        qkv, qkv, qkv, valid_seq_len=10235
    )
    assert out.shape == qkv.shape
    assert dispatched == [((1, 10240, 2, 128), (1, 10235, 2, 128))]
    cache = pipeline.attention_runtime.find_resource(H3DitAttnCuteCache)
    assert cache is not None
    pipeline.attention_runtime.cleanup()
    assert not cache.workspaces


def _make_dynamic_fp8_model_config(**overrides: object) -> DiffusionModelConfig:
    return _make_model_config(
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8),
        dynamic_weight_quant=True,
        **overrides,
    )


# NVFP4 packs a scale per 16 input elements, so every quantized Linear needs an
# in_features that is a multiple of 16.  The released checkpoint satisfies this
# (96, 32, 5120, 5376, 7168, 14336, 2688), but _TINY_CONFIG does not, so widen
# the dimensions that feed a Linear.
_NVFP4_SHAPES: dict[str, object] = {
    "num_attention_heads": 2,
    "attention_head_dim": 16,
    "hidden_size": 32,
    "ffn_dim": 32,
    "in_channels": 16,
    "audio_in_channels": 16,
    "text_dim": 16,
    "time_embed_hidden_dim": 32,
    "time_embed_dim": 32,
    "rope_freq_dim": 2,
}


def _make_dynamic_nvfp4_model_config(**overrides: object) -> DiffusionModelConfig:
    return _make_model_config(
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        dynamic_weight_quant=True,
        force_dynamic_quantization=True,
        **(_NVFP4_SHAPES | overrides),
    )


def test_nvfp4_requires_forced_dynamic_activation_quantization() -> None:
    """Without it NVFP4LinearMethod reads an uninitialized input_scale.

    Measured on B200 for an uncalibrated checkpoint: ~105% relative error
    versus ~15% with the flag set, and it fails silently.
    """
    with pytest.raises(NotImplementedError, match="force_dynamic_quantization"):
        h3.MiniMaxH3Transformer3DModel(
            _make_model_config(
                quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
                dynamic_weight_quant=True,
                force_dynamic_quantization=False,
                **_NVFP4_SHAPES,
            )
        )


@pytest.mark.parametrize("required_field", tuple(_TINY_CONFIG))
def test_transformer_rejects_missing_required_architecture_field(
    required_field: str,
) -> None:
    with pytest.raises(AttributeError, match=required_field):
        h3.MiniMaxH3Transformer3DModel(_make_model_config(omitted_fields=(required_field,)))


def _initialize_weights(module: nn.Module, scale: float = 0.02) -> None:
    generator = torch.Generator(device="cpu").manual_seed(7)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.fill_(1.0)
            else:
                # Draw on CPU so the values stay identical regardless of the
                # device the model lives on, then copy onto the parameter.
                parameter.copy_(
                    torch.randn(
                        parameter.shape,
                        dtype=parameter.dtype,
                        device="cpu",
                        generator=generator,
                    )
                    * scale
                )


def test_transformer_accepts_dynamic_fp8_configuration() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_dynamic_fp8_model_config())

    assert model.context_embedder.weight.dtype == torch.float8_e4m3fn
    assert not model.context_embedder.force_dynamic_quantization


def test_adaln_modulation_keeps_dynamic_fp8_input_high_precision() -> None:
    class _RecordingFP8Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(1, 1, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.dtype = torch.bfloat16
            self.input_dtypes: list[torch.dtype] = []

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.input_dtypes.append(hidden_states.dtype)
            return torch.zeros(1, 216, dtype=torch.bfloat16)

    modulation = h3.MiniMaxH3AdaLayerNormModulation(
        time_embed_dim=6,
        hidden_size=12,
        model_config=_make_dynamic_fp8_model_config(),
    )
    spy = _RecordingFP8Linear()
    modulation.linear = spy

    modulation(torch.randn(1, 6))

    assert spy.input_dtypes == [torch.bfloat16]


@pytest.mark.parametrize(
    ("quant_algo", "dynamic_weight_quant"),
    [
        (QuantAlgo.FP8_BLOCK_SCALES, False),
        (QuantAlgo.W4A8_AWQ, True),
        (QuantAlgo.W4A8_AWQ, False),
    ],
)
def test_transformer_rejects_unvalidated_quantization_modes(
    quant_algo: QuantAlgo,
    dynamic_weight_quant: bool,
) -> None:
    with pytest.raises(NotImplementedError, match="pre-quantized NVFP4 / FP8 checkpoint"):
        h3.MiniMaxH3Transformer3DModel(
            _make_model_config(
                quant_config=QuantConfig(quant_algo=quant_algo),
                dynamic_weight_quant=dynamic_weight_quant,
            )
        )


def test_transformer_excludes_small_media_projections_from_fp8_blockwise() -> None:
    model = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(
            quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
            dynamic_weight_quant=True,
            hidden_size=128,
            ffn_dim=256,
            text_dim=128,
            time_embed_dim=128,
            num_attention_heads=1,
            attention_head_dim=128,
        )
    )
    for module in (model.proj_in, model.audio_proj_in, model.proj_out, model.audio_proj_out):
        assert not module.has_any_quant
        assert module.weight.dtype == torch.float32
    assert model.context_embedder.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert model.context_embedder.weight.dtype == torch.float8_e4m3fn


def test_transformer_accepts_dynamic_nvfp4_configuration() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_dynamic_nvfp4_model_config())

    assert model.model_config.quant_config.quant_algo == QuantAlgo.NVFP4
    assert model.model_config.dynamic_weight_quant


@pytest.mark.parametrize("algo", [QuantAlgo.FP8, QuantAlgo.FP8_BLOCK_SCALES, QuantAlgo.NVFP4])
def test_vsa_gate_loads_bf16_weights_with_dynamic_quantization(algo: QuantAlgo) -> None:
    config = _make_model_config(
        quant_config=QuantConfig(quant_algo=algo),
        dynamic_weight_quant=True,
        force_dynamic_quantization=True,
    )
    config.skip_create_weights_in_init = True
    config.attention = AttentionConfig(backend="TRTLLM")
    config.attention_metadata_state = create_attention_metadata_state()
    attention = attention_module.MiniMaxH3VSAAttention(
        model_config=config,
        hidden_size=128,
        num_attention_heads=1,
        attention_head_dim=128,
        qk_norm_eps=1e-5,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(attention.attn, H3PrimsRoutedAttention)
    gate = attention.to_gate_compress
    gate.create_weights()
    name = "transformer_blocks.0.attn.to_gate_compress"
    weight = torch.linspace(-0.25, 0.25, 128 * 128, dtype=torch.bfloat16).reshape(128, 128)
    assert gate.load_checkpoint(name, {f"{name}.weight": weight}, config) == []
    torch.testing.assert_close(gate.weight, weight, rtol=0, atol=0)


def test_vsa_direct_construction_validates_quant_exclusions() -> None:
    sage = SageQuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16)
    config = _make_model_config()
    config.skip_create_weights_in_init = True
    config.attention = AttentionConfig.model_construct(
        backend="TRTLLM", quant_attention_config=sage
    )
    config.attention_metadata_state = create_attention_metadata_state()
    attention = attention_module.MiniMaxH3VSAAttention(
        model_config=config,
        hidden_size=128,
        num_attention_heads=1,
        attention_head_dim=128,
        qk_norm_eps=1e-5,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(attention.attn, H3PrimsRoutedAttention)

    cute_vsa_config = _make_model_config()
    cute_vsa_config.skip_create_weights_in_init = True
    cute_vsa_config.attention = AttentionConfig(backend="CUTEDSL")
    cute_vsa = attention_module.MiniMaxH3VSAAttention(
        model_config=cute_vsa_config,
        hidden_size=128,
        num_attention_heads=1,
        attention_head_dim=128,
        qk_norm_eps=1e-5,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(cute_vsa.attn, H3BlockSparseAttention)

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3AttentionRuntime,
        H3PrimsRoutedPlanCache,
        H3ScheduledQuantAttention,
    )

    ignore_runtime = H3AttentionRuntime()
    ignore_config = _make_model_config()
    ignore_config.skip_create_weights_in_init = True
    ignore_config.attention = AttentionConfig.model_construct(
        backend="TRTLLM",
        quant_attention_config=sage.model_copy(update={"ignore": ["transformer_blocks.0.attn"]}),
    )
    ignored_vsa = attention_module.MiniMaxH3VSAAttention(
        model_config=ignore_config,
        hidden_size=128,
        num_attention_heads=1,
        attention_head_dim=128,
        qk_norm_eps=1e-5,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
        attention_runtime=ignore_runtime,
    )
    assert isinstance(ignored_vsa.attn, H3PrimsRoutedAttention)
    assert ignored_vsa.attn.recipe is None
    assert ignored_vsa.attn.plan_cache is ignore_runtime.find_resource(
        H3PrimsRoutedPlanCache, scope="bf16"
    )
    assert ignore_runtime.find_resource(H3PrimsRoutedPlanCache) is None

    step_runtime = H3AttentionRuntime()
    step_config = _make_model_config()
    step_config.skip_create_weights_in_init = True
    step_config.attention = AttentionConfig.model_construct(
        backend="TRTLLM", quant_attention_config=sage.model_copy(update={"ignore_steps": [0]})
    )
    step_vsa = attention_module.MiniMaxH3VSAAttention(
        model_config=step_config,
        hidden_size=128,
        num_attention_heads=1,
        attention_head_dim=128,
        qk_norm_eps=1e-5,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
        attention_runtime=step_runtime,
    )
    assert isinstance(step_vsa.attn, H3ScheduledQuantAttention)
    assert isinstance(step_vsa.attn.quantized, H3PrimsRoutedAttention)
    assert isinstance(step_vsa.attn.unquantized, H3PrimsRoutedAttention)
    assert step_vsa.attn.quantized.recipe is not None
    assert step_vsa.attn.unquantized.recipe is None
    assert step_vsa.attn.quantized.plan_cache is step_runtime.find_resource(H3PrimsRoutedPlanCache)
    assert step_vsa.attn.unquantized.plan_cache is step_runtime.find_resource(
        H3PrimsRoutedPlanCache, scope="bf16"
    )
    assert step_vsa.attn.quantized.plan_cache is not step_vsa.attn.unquantized.plan_cache


@pytest.mark.parametrize(
    "algo,alignment", [(QuantAlgo.FP8_BLOCK_SCALES, 128), (QuantAlgo.NVFP4, 32)]
)
def test_quantized_mlp_shards_paired_intermediate_channels(
    algo: QuantAlgo, alignment: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    config = _make_model_config(
        quant_config=QuantConfig(quant_algo=algo), dynamic_weight_quant=True
    )
    channels = torch.arange(3 * alignment)
    for rank, shard in enumerate((channels[: 2 * alignment], channels[2 * alignment :])):
        config.mapping = Mapping(world_size=2, tp_size=2, rank=rank)
        mlp = gated_mlp_module.GatedMLP(
            hidden_size=128,
            intermediate_size=len(channels),
            bias=False,
            dtype=torch.bfloat16,
            config=config,
            reduce_output=False,
        )
        assert mlp.gate_up_proj.out_features == 2 * mlp.down_proj.in_features == 2 * len(shard)
        for name in ("gate", "up"):
            torch.testing.assert_close(mlp.gate_up_proj.load_shard(channels, name=name), shard)
        torch.testing.assert_close(mlp.down_proj.load_shard(channels[None, :]), shard[None, :])


def test_deferred_mlp_preserves_shards_for_excluded_projections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    quant = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, exclude_modules=["*ff.down_proj"])
    config = _make_model_config(quant_config=quant, dynamic_weight_quant=True)
    config.skip_create_weights_in_init = True
    config.mapping = Mapping(world_size=2, tp_size=2, rank=1)
    mlp = gated_mlp_module.GatedMLP(
        hidden_size=128,
        intermediate_size=192,
        bias=False,
        dtype=torch.bfloat16,
        config=config,
        reduce_output=False,
    )
    assert mlp.gate_up_proj.out_features == 192
    name = "transformer_blocks.0.ff.down_proj"
    down = mlp.down_proj
    with pytest.raises(ValueError, match="splits a quantization block"):
        down.load_shard(torch.ones(1, 2), span=128)
    down.disable_quantization()
    down.create_weights()
    weight = torch.arange(128 * 192, dtype=torch.bfloat16).reshape(128, 192)
    assert down.load_checkpoint(name, {f"{name}.weight": weight}, config) == []
    torch.testing.assert_close(down.weight, weight[:, 96:], rtol=0, atol=0)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and get_sm_version() in (100, 103)),
    reason="FP8 block-scale packed SM100 FFN path requires SM100 or SM103",
)
def test_fp8_block_scales_forward_with_excluded_ff_down_proj() -> None:
    torch.manual_seed(0)
    config = _make_model_config(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
            exclude_modules=["*ff.down_proj"],
        ),
        dynamic_weight_quant=True,
        num_layers=1,
        num_refiner_layers=0,
        hidden_size=128,
        ffn_dim=256,
        text_dim=128,
        time_embed_dim=128,
        num_attention_heads=1,
        attention_head_dim=128,
    )
    model = h3.MiniMaxH3Transformer3DModel(config).to("cuda").eval()
    block_ff = model.transformer_blocks[0].ff
    assert block_ff.gate_up_proj.has_fp8_block_scales
    assert not block_ff.down_proj.has_fp8_block_scales
    assert block_ff.gate_up_proj.packed_sm100
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("weight_scale") or ("norm" in name and name.endswith("weight")):
                param.fill_(1.0)
            elif param.dtype == torch.float8_e4m3fn:
                param.fill_(0.0625)
            else:
                param.fill_(0.01)
    model.post_load_weights()
    inputs = _model_inputs("cuda") | {
        "encoder_hidden_states": torch.randn(1, 1, 128, device="cuda"),
    }
    with torch.inference_mode():
        out = model(**inputs)
    assert out.sample.shape == (1, 2, 2)
    assert out.audio_sample.shape == (1, 1, 3)
    assert torch.isfinite(out.sample).all()
    assert torch.isfinite(out.audio_sample).all()


def test_post_load_quantizes_nvfp4_projections_like_fp8() -> None:
    """NVFP4 gets the same FP32-projection treatment as FP8: they are quantized."""
    model = h3.MiniMaxH3Transformer3DModel(_make_dynamic_nvfp4_model_config())

    model.post_load_weights()

    for projection in (
        model.proj_in,
        model.audio_proj_in,
        model.proj_out,
        model.audio_proj_out,
    ):
        assert projection.has_any_quant
        assert projection.weight.dtype != torch.float32
    # time_embedder is a plain nn.Linear, so it stays FP32 under either algorithm.
    assert model.time_embedder.linear_1.weight.dtype == torch.float32


def test_post_load_preserves_dynamic_fp8_projection_weights() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_dynamic_fp8_model_config())

    model.post_load_weights()

    assert model.proj_in.weight.dtype == torch.float8_e4m3fn
    assert model.audio_proj_in.weight.dtype == torch.float8_e4m3fn
    assert model.proj_out.weight.dtype == torch.float8_e4m3fn
    assert model.audio_proj_out.weight.dtype == torch.float8_e4m3fn


@requires_cuda
def test_transformer_keeps_dynamic_fp8_linear_inputs_high_precision() -> None:
    class _RecordingFP8Linear(nn.Module):
        has_nvfp4 = False

        def __init__(self, out_features: int, output_dtype: torch.dtype) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(out_features, 1, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.dtype = output_dtype
            self.out_features = out_features
            self.output_dtype = output_dtype
            self.has_any_quant = True
            self.input_dtypes: list[torch.dtype] = []

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.input_dtypes.append(hidden_states.dtype)
            return torch.zeros(
                (*hidden_states.shape[:-1], self.out_features),
                dtype=self.output_dtype,
                device=hidden_states.device,
            )

    model = h3.MiniMaxH3Transformer3DModel(_make_dynamic_fp8_model_config()).to("cuda")
    spies = {
        "context_embedder": _RecordingFP8Linear(12, torch.bfloat16),
        "proj_in": _RecordingFP8Linear(12, torch.float32),
        "audio_proj_in": _RecordingFP8Linear(12, torch.float32),
        "norm_out.linear": _RecordingFP8Linear(24, torch.bfloat16),
        "proj_out": _RecordingFP8Linear(2, torch.float32),
        "audio_proj_out": _RecordingFP8Linear(3, torch.float32),
    }
    model.context_embedder = spies["context_embedder"]
    model.proj_in = spies["proj_in"]
    model.audio_proj_in = spies["audio_proj_in"]
    model.norm_out.linear = spies["norm_out.linear"]
    model.proj_out = spies["proj_out"]
    model.audio_proj_out = spies["audio_proj_out"]

    model(**_model_inputs("cuda"))

    assert all(spy.input_dtypes for spy in spies.values())
    assert all(
        input_dtype != torch.float8_e4m3fn
        for spy in spies.values()
        for input_dtype in spy.input_dtypes
    )


def _initialize_diffusers_golden_weights(module: nn.Module) -> None:
    """Initialize reproducible weights shared with the pinned Diffusers oracle."""
    offset = 0
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.fill_(1.0)
            else:
                values = torch.arange(
                    offset,
                    offset + parameter.numel(),
                    dtype=torch.float32,
                    device=parameter.device,
                ).reshape(parameter.shape)
                parameter.copy_((torch.sin(values * 0.137) * 0.02).to(parameter.dtype))
            offset += parameter.numel()


def _diffusers_golden_inputs(device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.tensor([[[-0.75, -0.25], [0.25, 0.75]]], device=device),
        "audio_hidden_states": torch.tensor([[[-0.5, 0.125, 0.875]]], device=device),
        "encoder_hidden_states": torch.tensor([[[0.1, -0.2, 0.3, -0.4, 0.5]]], device=device),
        "timestep": torch.tensor([1.0], device=device),
        "conditioning_timesteps": torch.tensor([0.0, 0.75], device=device),
        "timestep_indices": torch.tensor([0, 1, 1, 0], device=device),
        "token_tags": torch.tensor([1, 0, 2, 0], device=device),
        "position_ids": torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 1]], device=device),
        "video_indices": torch.tensor([1, 3], device=device),
        "audio_indices": torch.tensor([2], device=device),
        "text_indices": torch.tensor([0], device=device),
    }


def _model_inputs(device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {
        "hidden_states": torch.randn(1, 2, 2, device=device),
        "audio_hidden_states": torch.randn(1, 1, 3, device=device),
        "encoder_hidden_states": torch.randn(1, 1, 5, device=device),
        "timestep": torch.tensor([1.0], device=device),
        "conditioning_timesteps": torch.tensor([0.0, 0.75], device=device),
        "timestep_indices": torch.tensor([0, 1, 1, 0], device=device),
        "token_tags": torch.tensor([1, 0, 2, 0], device=device),
        "position_ids": torch.tensor(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 1]],
            device=device,
        ),
        "video_indices": torch.tensor([1, 3], device=device),
        "audio_indices": torch.tensor([2], device=device),
        "text_indices": torch.tensor([0], device=device),
    }


def _reference_linear(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    return F.linear(hidden_states, module.weight, module.bias)


def _reference_rms_norm(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    variance = hidden_states.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    normalized = hidden_states.to(torch.float32) * torch.rsqrt(variance + module.variance_epsilon)
    return module.weight * normalized.to(hidden_states.dtype)


def _reference_rotary_emb(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotary_states = hidden_states[..., :rotary_dim]
    first_half, second_half = rotary_states.chunk(2, dim=-1)
    rotated_states = torch.cat((-second_half, first_half), dim=-1)
    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    return torch.cat(
        (
            rotary_states * cos + rotated_states * sin,
            hidden_states[..., rotary_dim:],
        ),
        dim=-1,
    )


@requires_cuda
def test_rope_dispatch_compiles_fullgraph():
    hidden_states = torch.randn((1, 17, 2, 128), device="cuda", dtype=torch.bfloat16)
    angles = torch.randn((17, 96), device="cuda")
    cos, sin = angles.cos(), angles.sin()
    compiled = torch.compile(attention_module.apply_minimax_h3_rotary_emb, fullgraph=True)
    # Inductor fuses the products and the add into FP32 with one rounding, so the compiled
    # result differs from the eager reference by BF16 rounding noise only.
    torch.testing.assert_close(
        compiled(hidden_states, cos, sin),
        _reference_rotary_emb(hidden_states, cos, sin),
        rtol=2**-6,
        atol=2**-6,
    )


@requires_cuda
def test_attention_dispatches_fused_qk_norm_rope_per_instance(monkeypatch):
    """The fused QK-norm + RoPE kernel is selected by the attention instance's flag.

    The same tiny model runs with the flag on (kernel observed) and off (eager norm + RoPE);
    the kernel computes in FP32 with one rounding where eager rounds at every step, so the
    outputs agree to BF16 rounding noise rather than bit for bit.
    """
    inputs = _model_inputs("cuda")
    calls = []
    fused = attention_module.apply_minimax_h3_qk_norm_rope_bf16

    def tracked(*args, **kwargs):
        calls.append(True)
        return fused(*args, **kwargs)

    monkeypatch.setattr(attention_module, "apply_minimax_h3_qk_norm_rope_bf16", tracked)
    outputs = {}
    for fuse in (True, False):
        torch.manual_seed(0)
        # The kernel needs head_dim 128 and a rotary width that is a multiple of 32
        # (rope_freq_dim 16 gives the checkpoint's 96), not _TINY_CONFIG's 8 and 6.
        config = _make_model_config(
            num_layers=1, num_refiner_layers=1, attention_head_dim=128, rope_freq_dim=16
        )
        model = h3.MiniMaxH3Transformer3DModel(config).to("cuda").eval()
        _initialize_weights(model, scale=0.1)
        model.requires_grad_(False)
        attentions = [m for m in model.modules() if isinstance(m, h3.MiniMaxH3Attention)]
        assert attentions and all(m.fuse_qk_norm_rope for m in attentions)
        for attention in attentions:
            attention.fuse_qk_norm_rope = fuse
        before = len(calls)
        with torch.inference_mode():
            outputs[fuse] = model(**inputs)
        if fuse:
            assert len(calls) > before
        else:
            assert len(calls) == before

    torch.testing.assert_close(outputs[True].sample, outputs[False].sample, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(
        outputs[True].audio_sample, outputs[False].audio_sample, rtol=2e-2, atol=2e-3
    )


@requires_cuda
@pytest.mark.parametrize("grad_input", ["hidden_states", "cos", "sin"])
def test_rope_preserves_autograd_fallback(grad_input):
    hidden_states = torch.randn((1, 7, 2, 8), device="cuda", dtype=torch.bfloat16)
    angles = torch.randn((7, 6), device="cuda")
    cos, sin = angles.cos(), angles.sin()
    target = {"hidden_states": hidden_states, "cos": cos, "sin": sin}[grad_input]
    target.requires_grad_(True)
    actual = attention_module.apply_minimax_h3_rotary_emb(hidden_states, cos, sin)
    expected = _reference_rotary_emb(hidden_states, cos, sin)
    (actual_grad,) = torch.autograd.grad(actual.sum(), target)
    (expected_grad,) = torch.autograd.grad(expected.sum(), target)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_grad, expected_grad)


def _reference_rope(
    module: nn.Module,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    frequencies = position_ids.to(torch.float32).unsqueeze(-1) * module.inv_freq.view(1, 1, -1)
    frequencies = torch.cat(frequencies.unbind(dim=1), dim=-1)
    frequencies = torch.cat((frequencies, frequencies), dim=-1)
    return frequencies.cos(), frequencies.sin()


def _reference_attention(
    module: nn.Module,
    hidden_states: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    batch_size, sequence_length = hidden_states.shape[:2]
    qkv = _reference_linear(module.qkv_proj, hidden_states)
    inner_dim = module.local_num_attention_heads * module.head_dim
    query, key, value = qkv.split((inner_dim, inner_dim, inner_dim), dim=-1)
    query = query.view(
        batch_size,
        sequence_length,
        module.local_num_attention_heads,
        module.head_dim,
    )
    key = key.view(
        batch_size,
        sequence_length,
        module.local_num_key_value_heads,
        module.head_dim,
    )
    query = _reference_rms_norm(module.norm_q, query)
    key = _reference_rms_norm(module.norm_k, key)
    if rotary_emb is not None:
        query = _reference_rotary_emb(query, *rotary_emb)
        key = _reference_rotary_emb(key, *rotary_emb)

    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.view(
        batch_size,
        sequence_length,
        module.local_num_key_value_heads,
        module.head_dim,
    ).transpose(1, 2)
    attention_output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        scale=module.head_dim**-0.5,
    )
    attention_output = attention_output.transpose(1, 2).flatten(2)
    return _reference_linear(module.to_out[0], attention_output)


def _reference_feed_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    gate, up = _reference_linear(module.gate_up_proj, hidden_states).chunk(2, dim=-1)
    return _reference_linear(module.down_proj, F.silu(gate) * up)


def _reference_timestep_embedding(
    model: h3.MiniMaxH3Transformer3DModel,
    timestep: torch.Tensor,
) -> torch.Tensor:
    half_dim = model.config.freq_dim // 2
    exponent = -torch.log(torch.tensor(10000.0, device=timestep.device)) * torch.arange(
        half_dim, dtype=torch.float32, device=timestep.device
    )
    frequencies = torch.exp(exponent / half_dim)
    sinusoidal = timestep[:, None].to(torch.float32) * frequencies[None, :]
    sinusoidal = torch.cat((sinusoidal.cos(), sinusoidal.sin()), dim=-1)
    hidden_states = _reference_linear(model.time_embedder.linear_1, sinusoidal)
    hidden_states = F.silu(hidden_states)
    return _reference_linear(model.time_embedder.linear_2, hidden_states)


def _reference_one_layer_forward(
    model: h3.MiniMaxH3Transformer3DModel,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    assert len(model.token_refiner.refiner_blocks) == 1
    assert len(model.transformer_blocks) == 1

    text_embeds = _reference_linear(
        model.context_embedder,
        inputs["encoder_hidden_states"].to(model.context_embedder.weight.dtype),
    )
    refiner_block = model.token_refiner.refiner_blocks[0]
    normalized = _reference_rms_norm(refiner_block.norm1, text_embeds)
    text_embeds = text_embeds + _reference_attention(refiner_block.attn, normalized)
    normalized = _reference_rms_norm(refiner_block.norm2, text_embeds)
    text_embeds = text_embeds + _reference_feed_forward(refiner_block.ff, normalized)
    text_embeds = _reference_rms_norm(model.token_refiner.final_norm, text_embeds)

    video_embeds = _reference_linear(
        model.proj_in,
        inputs["hidden_states"].to(model.proj_in.weight.dtype),
    ).to(text_embeds.dtype)
    audio_embeds = _reference_linear(
        model.audio_proj_in,
        inputs["audio_hidden_states"].to(model.audio_proj_in.weight.dtype),
    ).to(text_embeds.dtype)
    packed_hidden_states = text_embeds.new_zeros(
        (text_embeds.shape[0], inputs["position_ids"].shape[0], text_embeds.shape[-1])
    )
    packed_hidden_states[:, inputs["text_indices"]] = text_embeds
    packed_hidden_states[:, inputs["video_indices"]] = video_embeds
    packed_hidden_states[:, inputs["audio_indices"]] = audio_embeds

    temb = _reference_timestep_embedding(model, inputs["conditioning_timesteps"])
    adaln_indices = inputs["timestep_indices"] * h3.MINIMAX_H3_MODALITY_NUM + inputs[
        "token_tags"
    ].clamp(min=0)
    rotary_emb = _reference_rope(model.rope, inputs["position_ids"])
    block = model.transformer_blocks[0]
    modulation = _reference_linear(
        block.adaln_proj.linear,
        F.silu(temb).to(block.adaln_proj.linear.weight.dtype),
    )
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.view(
        -1, 6 * model.config.hidden_size
    ).chunk(6, dim=-1)

    normalized = _reference_rms_norm(block.norm1, packed_hidden_states)
    normalized = normalized * (1.0 + scale_msa[adaln_indices]) + shift_msa[adaln_indices]
    packed_hidden_states = packed_hidden_states + gate_msa[adaln_indices] * _reference_attention(
        block.attn, normalized, rotary_emb
    )
    normalized = _reference_rms_norm(block.norm2, packed_hidden_states)
    normalized = normalized * (1.0 + scale_mlp[adaln_indices]) + shift_mlp[adaln_indices]
    packed_hidden_states = packed_hidden_states + gate_mlp[adaln_indices] * _reference_feed_forward(
        block.ff, normalized
    )

    shift, scale = _reference_linear(
        model.norm_out.linear,
        F.silu(temb).to(model.norm_out.linear.weight.dtype),
    ).chunk(2, dim=-1)
    packed_hidden_states = _reference_rms_norm(model.norm_out.norm, packed_hidden_states)
    packed_hidden_states = (
        packed_hidden_states * (1.0 + scale[inputs["timestep_indices"]])
        + shift[inputs["timestep_indices"]]
    )
    packed_hidden_states = packed_hidden_states.to(model.proj_out.weight.dtype)
    video_output = _reference_linear(model.proj_out, packed_hidden_states).index_select(
        1, inputs["video_indices"]
    )
    audio_output = _reference_linear(model.audio_proj_out, packed_hidden_states).index_select(
        1, inputs["audio_indices"]
    )
    return video_output, audio_output


def test_partial_rope_matches_split_half_reference_and_preserves_tail() -> None:
    hidden_states = torch.arange(1 * 2 * 1 * 8, dtype=torch.float32).view(1, 2, 1, 8)
    position_ids = torch.tensor([[0, 0, 0], [1, 2, 3]])
    cos, sin = h3.MiniMaxH3RotaryPosEmbed(rope_freq_dim=1)(position_ids)

    actual = attention_module.apply_minimax_h3_rotary_emb(hidden_states, cos, sin)

    rotary = hidden_states[..., :6]
    first_half, second_half = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second_half, first_half), dim=-1)
    expected_prefix = rotary * cos[None, :, None, :] + rotated * sin[None, :, None, :]
    expected = torch.cat((expected_prefix, hidden_states[..., 6:]), dim=-1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[..., 6:], hidden_states[..., 6:])


def test_attention_supports_inner_width_larger_than_residual_width() -> None:
    attention = h3.MiniMaxH3Attention(
        hidden_size=12,
        num_attention_heads=2,
        attention_head_dim=8,
        qk_norm_eps=1e-5,
        model_config=_make_model_config(),
        layer_idx=0,
        module_name="test.attn",
    )
    _initialize_weights(attention)
    captured_shapes = {}

    def _identity_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        captured_shapes.update(query=query.shape, key=key.shape, value=value.shape)
        return query

    attention._attn_impl = _identity_attention
    output = attention(torch.randn(1, 3, 12, dtype=torch.bfloat16))

    assert captured_shapes == {
        "query": torch.Size([1, 3, 16]),
        "key": torch.Size([1, 3, 16]),
        "value": torch.Size([1, 3, 16]),
    }
    assert output.shape == (1, 3, 12)


def test_transformer_blocks_flatten_tokens_for_trt_gated_mlp() -> None:
    class _ZeroAttention(nn.Module):
        def forward(
            self,
            hidden_states: torch.Tensor,
            *args: object,
            **kwargs: object,
        ) -> torch.Tensor:
            del args, kwargs
            return torch.zeros_like(hidden_states)

    class _RequireTwoDimensionalFFN(nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            assert hidden_states.ndim == 2
            return torch.zeros_like(hidden_states)

    class _ZeroAdaLN(nn.Module):
        def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
            table = torch.zeros(temb.shape[0] * 3, 12, dtype=temb.dtype)
            return (table,) * 6

    model_config = _make_model_config()
    refiner_block = h3.MiniMaxH3TokenRefinerBlock(
        hidden_size=12,
        num_attention_heads=2,
        attention_head_dim=8,
        ffn_dim=16,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        model_config=model_config,
        layer_idx=0,
    )
    refiner_block.norm1 = nn.Identity()
    refiner_block.norm2 = nn.Identity()
    refiner_block.attn = _ZeroAttention()
    refiner_block.ff = _RequireTwoDimensionalFFN()
    refiner_block(torch.randn(1, 4, 12))

    transformer_block = h3.MiniMaxH3TransformerBlock(
        hidden_size=12,
        num_attention_heads=2,
        attention_head_dim=8,
        ffn_dim=16,
        time_embed_dim=6,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        model_config=model_config,
        layer_idx=0,
    )
    transformer_block.norm1 = nn.Identity()
    transformer_block.norm2 = nn.Identity()
    transformer_block.attn = _ZeroAttention()
    transformer_block.ff = _RequireTwoDimensionalFFN()
    transformer_block.adaln_proj = _ZeroAdaLN()
    transformer_block(
        torch.randn(1, 4, 12),
        torch.randn(2, 6),
        torch.tensor([0, 1, 2, 3]),
        (torch.empty(0), torch.empty(0)),
    )


@requires_cuda
def test_forward_builds_timestep_modality_adaln_indices() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config()).to("cuda")
    _initialize_weights(model)

    class _CaptureBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adaln_indices: torch.Tensor | None = None
            self.attention_timestep: torch.Tensor | None = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            temb: torch.Tensor,
            adaln_indices: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            key_padding_mask: torch.Tensor | None,
            timestep: torch.Tensor,
            valid_seq_len: int | None = None,
        ) -> torch.Tensor:
            del temb, rotary_emb, key_padding_mask
            self.adaln_indices = adaln_indices.clone()
            self.attention_timestep = timestep.clone()
            return hidden_states

    capture_block = _CaptureBlock()
    model.transformer_blocks = nn.ModuleList([capture_block])
    model(**_model_inputs("cuda"))

    # row = timestep_index * 3 + modality_tag
    torch.testing.assert_close(
        capture_block.adaln_indices,
        torch.tensor([1, 3, 5, 0], dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(capture_block.attention_timestep, torch.tensor([1.0], device="cuda"))


@requires_cuda
def test_stack_cache_normalizes_reused_rows_for_video_and_audio() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config(num_layers=2)).to("cuda")
    _initialize_weights(model)
    inputs = _model_inputs("cuda")
    stack_input: weakref.ReferenceType[torch.Tensor] | None = None

    def track_input(_block: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        nonlocal stack_input
        stack_input = weakref.ref(args[0])

    def check_released(_block: nn.Module, _args: tuple[torch.Tensor, ...]) -> None:
        assert stack_input is not None and stack_input() is None

    with (
        torch.inference_mode(),
        model.transformer_blocks[0].register_forward_pre_hook(track_input),
        model.transformer_blocks[1].register_forward_pre_hook(check_released),
    ):
        expected = model(**inputs)

    cached_state: torch.Tensor | None = None
    deferred_residual_seen = False

    def observe_final_norm(
        _norm: nn.Module, _args: tuple[object, ...], kwargs: dict[str, object]
    ) -> None:
        nonlocal deferred_residual_seen
        deferred_residual_seen = kwargs.get("prev_residual_add") is not None

    def compute_stack(
        state: torch.Tensor, compute: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        nonlocal cached_state
        original_state = state.clone()
        cached_state = compute(state)
        torch.testing.assert_close(state, original_state, rtol=0, atol=0)
        return cached_state

    with model.norm_out.register_forward_pre_hook(observe_final_norm, with_kwargs=True):
        computed = model(**inputs, stack_cache=compute_stack)
    assert deferred_residual_seen

    def reuse_stack(
        state: torch.Tensor, compute: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        del state, compute
        assert cached_state is not None
        return cached_state

    def unexpected_block_call(*args: object) -> None:
        pytest.fail("A cached step executed a transformer block")

    norm_inputs: list[torch.Tensor] = []

    def record_norm_input(_norm: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        norm_inputs.append(args[0])

    with (
        model.transformer_blocks[0].register_forward_pre_hook(unexpected_block_call),
        model.norm_out.register_forward_pre_hook(record_norm_input),
    ):
        reused = model(**inputs, stack_cache=reuse_stack)
    assert len(norm_inputs) == 1 and norm_inputs[0] is cached_state

    for actual in (computed, reused):
        torch.testing.assert_close(actual.sample, expected.sample, rtol=0, atol=0)
        torch.testing.assert_close(actual.audio_sample, expected.audio_sample, rtol=0, atol=0)


@requires_cuda
@torch.inference_mode()
def test_seacache_dit_step_parity() -> None:
    """Compare video and audio velocities on a lossy SeaCache hit with the uncached H3 DiT."""
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config(num_layers=2)).to("cuda").eval()
    _initialize_weights(model)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        inputs = {key: value.cuda() for key, value in _model_inputs().items()}

    cache = SeaCacheController(threshold=0.15, max_warmup_steps=2, max_continuous_cached_steps=1)
    cache.reset(4)

    def run_step(step: int):
        sigma = 0.25 - 0.01 * step
        inputs["timestep"].fill_(sigma)
        inputs["conditioning_timesteps"][1] = 1 - sigma
        video = inputs["hidden_states"].transpose(1, 2).reshape(1, 2, 2, 1, 1)
        return model(**inputs, stack_cache=partial(cache.step, step, sigma, video))

    for step in range(2):
        run_step(step)
        inputs["hidden_states"].add_(0.01)
        inputs["audio_hidden_states"].sub_(0.01)

    actual = run_step(2)
    assert cache.cached_steps == [2]
    reference = model(**inputs)
    for stream in ("sample", "audio_sample"):
        output = getattr(actual, stream)
        expected = getattr(reference, stream)
        assert output.shape == expected.shape
        expected = expected.float().flatten()
        observed = output.float().flatten()
        norm = expected.norm()
        assert norm > 0
        delta = observed - expected
        rel_l2 = (delta.norm() / norm).item()
        cosine = F.cosine_similarity(observed, expected, dim=0).item()
        stats = (
            f"H3 SeaCache {stream} {output.dtype} {tuple(output.shape)}: "
            f"{rel_l2=}, {cosine=}, max_abs={delta.abs().max().item()}"
        )
        print(stats)
        assert rel_l2 < 0.01 and cosine > 0.9999, stats


@requires_cuda
def test_static_context_is_numerically_identical_to_uncached_path() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config()).to("cuda")
    _initialize_weights(model)
    inputs = _model_inputs("cuda")

    uncached = model(**inputs)
    static_context = model.prepare_static_context(
        inputs["encoder_hidden_states"],
        inputs["position_ids"],
    )
    cached_inputs = inputs | {
        "encoder_hidden_states": None,
        "position_ids": None,
        "static_context": static_context,
    }
    cached = model(**cached_inputs)

    torch.testing.assert_close(cached.sample, uncached.sample, rtol=0, atol=0)
    torch.testing.assert_close(cached.audio_sample, uncached.audio_sample, rtol=0, atol=0)


@requires_cuda
@pytest.mark.parametrize("cached", [False, True], ids=["uncached", "cached_static_context"])
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("token_tags", [1, 0, 3, 0], "token_tags values must be one of"),
        ("token_tags", [1, 0, -2, 0], "token_tags values must be one of"),
        ("timestep_indices", [0, 1, 2, 0], "outside the timestep table"),
        ("timestep_indices", [0, -1, 1, 0], "outside the timestep table"),
        ("token_tags", [1, 0, 2], "token_tags and timestep_indices must match"),
        ("timestep_indices", [0, 1, 1, 0, 0], "token_tags and timestep_indices must match"),
    ],
    ids=["tag_high", "tag_low", "timestep_high", "timestep_low", "tag_short", "timestep_long"],
)
def test_forward_rejects_invalid_layout_before_the_fused_adaln_gather(
    monkeypatch: pytest.MonkeyPatch, cached: bool, field: str, value: list[int], message: str
) -> None:
    """Both forward paths range-check the packed layout; the fused AdaLN kernels gather ``mod[idx]`` unchecked."""

    def _unreachable_block(*args: object, **kwargs: object) -> torch.Tensor:
        pytest.fail("a transformer block ran before the layout was validated")

    monkeypatch.setattr(h3.MiniMaxH3TransformerBlock, "forward", _unreachable_block)
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config()).to("cuda")
    _initialize_weights(model)
    inputs = _model_inputs("cuda")
    if cached:
        inputs |= {
            "static_context": model.prepare_static_context(
                inputs["encoder_hidden_states"], inputs["position_ids"]
            ),
            "encoder_hidden_states": None,
            "position_ids": None,
        }
    inputs[field] = torch.tensor(value, device="cuda")

    with pytest.raises(ValueError, match=message):
        model(**inputs)


@requires_cuda
def test_tiny_nonzero_layer_transformer_matches_cpu_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _cpu_swiglu(hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        del kwargs
        gate, up = hidden_states.chunk(2, dim=-1)
        return F.silu(gate) * up

    monkeypatch.setattr(
        gated_mlp_module,
        "swiglu",
        _cpu_swiglu,
    )
    torch.manual_seed(11)
    model = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(num_layers=1, num_refiner_layers=1)
    ).to("cuda")
    _initialize_weights(model, scale=0.1)
    inputs = _model_inputs("cuda")

    expected_video, expected_audio = _reference_one_layer_forward(model, inputs)
    actual = model(**inputs)

    torch.testing.assert_close(actual.sample, expected_video, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(
        actual.audio_sample,
        expected_audio,
        rtol=2e-2,
        atol=2e-3,
    )


@requires_cuda
def test_transformer_block_is_fullgraph_compile_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _cpu_swiglu(hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        del kwargs
        gate, up = hidden_states.chunk(2, dim=-1)
        return F.silu(gate) * up

    monkeypatch.setattr(
        gated_mlp_module,
        "swiglu",
        _cpu_swiglu,
    )
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config(num_layers=1)).to("cuda")
    _initialize_weights(model, scale=0.1)
    block = model.transformer_blocks[0].eval()
    hidden_states = torch.randn(1, 4, 12, dtype=torch.bfloat16, device="cuda")
    temb = torch.randn(2, 6, dtype=torch.bfloat16, device="cuda")
    adaln_indices = torch.tensor([0, 1, 2, 3], device="cuda")
    rotary_emb = model.rope(
        torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 1]], device="cuda")
    )

    try:
        expected = block(hidden_states, temb, adaln_indices, rotary_emb)
        compiled_block = torch.compile(block, backend="eager", fullgraph=True)
        actual = compiled_block(hidden_states, temb, adaln_indices, rotary_emb)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()


def _attention_config(backend: str) -> AttentionConfig:
    """DECO is CUTEDSL under the DeCo-Attention recipe; a suffix adds a recipe or a sparse
    algorithm. Those configs skip the validator, which binds a recipe to the GPU generation."""
    if backend == "DECO":
        recipe = DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8")
        return AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe)
    backend, _, variant = backend.partition("+")
    if variant == "FP8":
        recipe = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")
        return AttentionConfig.model_construct(backend=backend, quant_attention_config=recipe)
    if variant == "NVFP4":
        recipe = QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8")
        return AttentionConfig.model_construct(backend=backend, quant_attention_config=recipe)
    if variant == "SKIP":
        sparse = SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0)
        return AttentionConfig.model_construct(backend=backend, sparse_attention_config=sparse)
    if variant == "SOL":
        sparse = SolAttentionConfig(tau=0.5, thresh_type="exact")
        return AttentionConfig.model_construct(backend=backend, sparse_attention_config=sparse)
    return AttentionConfig(backend=backend)


@pytest.mark.parametrize(
    ("backend", "mask", "trailing"),
    [
        ("VANILLA", True, False),
        ("FA4", True, True),
        ("TRTLLM", True, True),
        ("FLASHINFER", True, False),
        ("CUTEDSL", True, True),
        ("CUTEDSL+FP8", False, False),
        ("CUTEDSL+SKIP", False, False),
        ("CUDNN", False, False),
        ("DECO", True, True),
        ("FLASHINFER+NVFP4", False, False),
        ("TRTLLM+FP8", False, False),
        ("TRTLLM+SKIP", False, False),
        ("TRTLLM+SOL", True, True),
        ("CUTEDSL+SOL", False, False),
    ],
)
def test_padding_support_tracks_attention_backend(backend: str, mask: bool, trailing: bool) -> None:
    config = _make_model_config()
    config.attention = _attention_config(backend)
    model = h3.MiniMaxH3Transformer3DModel(config)

    assert model._supports_key_padding_mask is mask
    assert model.token_refiner._supports_key_padding_mask is mask
    assert model._requires_trailing_padding is trailing
    assert model._takes_token_tags is (backend == "DECO")


@requires_cuda
def test_vanilla_interior_padding_matches_the_unpadded_sequence() -> None:
    """A padded row between the tokens leaves the output of every valid row unchanged."""
    model = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(num_layers=1, num_refiner_layers=1)
    ).to("cuda")
    _initialize_weights(model, scale=0.1)
    inputs = _model_inputs("cuda")
    # The unpadded rows are text, video, audio, video; row 1 is inserted as padding.
    padded = inputs | {
        "token_tags": torch.tensor([1, -1, 0, 2, 0], device="cuda"),
        "timestep_indices": torch.tensor([0, 0, 1, 1, 0], device="cuda"),
        "position_ids": torch.tensor(
            [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 1]], device="cuda"
        ),
        "video_indices": torch.tensor([2, 4], device="cuda"),
        "audio_indices": torch.tensor([3], device="cuda"),
    }

    with torch.inference_mode():
        expected = model(**inputs)
        actual = model(**padded)

    torch.testing.assert_close(actual.sample, expected.sample, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(actual.audio_sample, expected.audio_sample, rtol=2e-2, atol=2e-3)


def test_deco_recipe_without_a_kernel_fails_at_load(monkeypatch) -> None:
    monkeypatch.setattr(deco_catalog, "deco_unavailable_reason", lambda *_: "no DeCo kernel")
    config = _make_model_config(num_layers=1, num_refiner_layers=1)
    config.attention = _attention_config("DECO")
    with pytest.raises(ValueError, match="no DeCo kernel"):
        h3.MiniMaxH3Transformer3DModel(config)


@requires_cuda
def test_deco_recipe_selects_deco_in_every_attention_layer(require_deco_kernels) -> None:
    require_deco_kernels()
    config = _make_model_config(num_layers=1, num_refiner_layers=1, attention_head_dim=128)
    config.attention = _attention_config("DECO")
    model = h3.MiniMaxH3Transformer3DModel(config)

    blocks = [*model.transformer_blocks, *model.token_refiner.refiner_blocks]
    assert len(blocks) == 2
    for block in blocks:
        assert isinstance(block, (h3.MiniMaxH3TransformerBlock, h3.MiniMaxH3TokenRefinerBlock))
        assert isinstance(block.attn.attn, H3DeCoAttention)


@requires_cuda
def test_deco_blocks_share_the_token_tags_and_the_padding_mask(monkeypatch) -> None:
    """The kernels keep one basis draw while every block passes the same tags and mask."""
    monkeypatch.setattr(deco_catalog, "deco_unavailable_reason", lambda *_: None)
    config = _make_model_config(num_layers=2, num_refiner_layers=1)
    config.attention = _attention_config("DECO")
    model = h3.MiniMaxH3Transformer3DModel(config).to("cuda")
    _initialize_weights(model)
    calls = []

    def record(self, q, k, v, *, key_padding_mask=None, token_tags=None, **kwargs):
        del k, v, kwargs
        calls.append((key_padding_mask, token_tags))
        return q

    monkeypatch.setattr(H3DeCoAttention, "forward", record)
    # A trailing padded row gives the joint blocks a key padding mask.
    inputs = _model_inputs("cuda") | {
        "timestep_indices": torch.tensor([0, 1, 1, 0, 0], device="cuda"),
        "token_tags": torch.tensor([1, 0, 2, 0, -1], device="cuda"),
        "position_ids": torch.tensor(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 1], [0, 0, 0]], device="cuda"
        ),
    }
    with torch.inference_mode():
        model(**inputs)

    masks, tags = zip(*(call for call in calls if isinstance(call[1], torch.Tensor)))
    assert len(tags) == len(model.transformer_blocks)
    # The refiner attends over text alone.
    refiner_tags = [call[1] for call in calls if not isinstance(call[1], torch.Tensor)]
    assert refiner_tags == [Modality.TEXT] * len(model.token_refiner.refiner_blocks)
    assert masks[0] is not None and all(mask is masks[0] for mask in masks)
    assert all(tag is tags[0] for tag in tags)


@requires_cuda
def test_forward_rejects_padded_rows_on_backend_that_ignores_the_mask() -> None:
    """Reject padding when the selected backend cannot express it."""
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config()).to("cuda")
    _initialize_weights(model)
    inputs = _model_inputs("cuda")
    # A negative tag marks a padded row, which is what builds the mask.
    inputs["token_tags"] = torch.tensor([1, 0, 2, -1], device="cuda")

    # The VANILLA model honours the mask, so it runs.
    model(**inputs)

    model._padding_delivery = H3PaddingDelivery.NONE
    with pytest.raises(NotImplementedError, match="key_padding_mask"):
        model(**inputs)


def _sm_at_least(major: int) -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= major


@requires_cuda
@pytest.mark.parametrize("backend", ["FA4", "TRTLLM", "CUTEDSL"])
def test_attention_backends_match_vanilla(backend: str) -> None:
    """Every supported backend must reproduce VANILLA bit-for-bit.

    Measured on B200 (sm_100): FA4, TRTLLM and CUTEDSL all match exactly. The
    same comparison on sm_89 shows TRTLLM diverging by >100%, so this is only
    meaningful on hardware the build actually targets.
    """
    if backend == "FA4":
        if not _sm_at_least(10):
            pytest.skip("FA4 parity requires SM100 or newer")
        assert FA4_AVAILABLE, "FA4 kernel not available; expected on the Blackwell CI runner"
    if backend in ("CUTEDSL", "TRTLLM") and not _sm_at_least(10):
        pytest.skip(f"{backend} parity requires SM100 or newer")

    # _model_inputs draws unseeded randoms, so build one set and share it.
    inputs = _model_inputs("cuda")
    outputs = {}
    for name in ("VANILLA", backend):
        # FA4 kernels are specialised per head dim; use the released
        # checkpoint's 128 rather than _TINY_CONFIG's 8.
        config = _make_model_config(num_layers=1, num_refiner_layers=1, attention_head_dim=128)
        config.attention = AttentionConfig(backend=name)
        if name == "TRTLLM":
            config.attention_metadata_state = create_attention_metadata_state()
        model = h3.MiniMaxH3Transformer3DModel(config).to("cuda").eval()
        _initialize_weights(model, scale=0.1)
        model.requires_grad_(False)
        with torch.inference_mode():
            outputs[name] = model(**inputs)

    torch.testing.assert_close(outputs[backend].sample, outputs["VANILLA"].sample, rtol=0, atol=0)
    torch.testing.assert_close(
        outputs[backend].audio_sample, outputs["VANILLA"].audio_sample, rtol=0, atol=0
    )


def test_excluded_modules_are_physically_unquantized() -> None:
    """Check exclusions in the loaded parameter layout."""
    quant_config = QuantConfig(quant_algo=QuantAlgo.FP8)
    quant_config.exclude_modules = ["*audio_proj_in*"]
    model = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(quant_config=quant_config, dynamic_weight_quant=True)
    )

    excluded = model.audio_proj_in
    quantized = model.proj_in

    assert excluded.quant_config.quant_algo is None
    assert quantized.quant_config.quant_algo == QuantAlgo.FP8

    # The excluded module must carry no FP8 scale parameters and no fp8 weight.
    excluded_params = {name for name, _ in excluded.named_parameters(recurse=False)}
    assert "weight_scale" not in excluded_params
    assert "input_scale" not in excluded_params
    assert excluded.weight.dtype is not torch.float8_e4m3fn
    assert not excluded.has_any_quant

    # The quantized peer still is quantized, so the exclusion is targeted.
    quantized_params = {name for name, _ in quantized.named_parameters(recurse=False)}
    assert "weight_scale" in quantized_params
    assert quantized.weight.dtype is torch.float8_e4m3fn


def test_released_checkpoint_mixed_dtype_contract() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config())

    assert model.proj_in.weight.dtype == torch.float32
    assert model.audio_proj_in.weight.dtype == torch.float32
    assert model.time_embedder.linear_1.weight.dtype == torch.float32
    assert model.time_embedder.linear_2.weight.dtype == torch.float32
    assert model.proj_out.weight.dtype == torch.float32
    assert model.audio_proj_out.weight.dtype == torch.float32
    assert model.rope.inv_freq.dtype == torch.float32
    assert model.context_embedder.weight.dtype == torch.bfloat16
    assert model.norm_out.linear.weight.dtype == torch.bfloat16


def test_transformer_reuses_optimized_rms_norm() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config(num_layers=1, num_refiner_layers=1))

    assert isinstance(model.token_refiner.refiner_blocks[0].norm1, h3.RMSNorm)
    assert isinstance(model.token_refiner.refiner_blocks[0].norm2, h3.RMSNorm)
    assert isinstance(model.token_refiner.final_norm, h3.RMSNorm)
    assert isinstance(model.transformer_blocks[0].norm1, h3.RMSNorm)
    assert isinstance(model.transformer_blocks[0].norm2, h3.RMSNorm)
    assert isinstance(model.norm_out.norm, h3.RMSNorm)


def test_diffusers_swiglu_weight_is_reordered_from_up_gate_to_gate_up() -> None:
    up = torch.full((2, 3), 11.0)
    gate = torch.full((2, 3), 29.0)
    down = torch.full((3, 2), 41.0)
    remapped = remap_feed_forward_weights(
        {
            "transformer_blocks.0.ff.net.0.proj.weight": torch.cat((up, gate)),
            "transformer_blocks.0.ff.net.2.weight": down,
        }
    )

    torch.testing.assert_close(remapped["transformer_blocks.0.ff.gate.weight"], gate)
    torch.testing.assert_close(remapped["transformer_blocks.0.ff.up.weight"], up)
    torch.testing.assert_close(remapped["transformer_blocks.0.ff.down_proj.weight"], down)


def test_weight_loader_reports_missing_linear_biases() -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config())
    weights = dict(model.state_dict())
    del weights["proj_in.bias"]
    with pytest.raises(ValueError, match=r"proj_in\.bias"):
        model.load_weights(weights)


def test_deferred_linear_weights_follow_transformer_device() -> None:
    reference = h3.MiniMaxH3Transformer3DModel(_make_model_config())
    config = _make_model_config()
    config.skip_create_weights_in_init = True
    candidate = h3.MiniMaxH3Transformer3DModel(config).to("meta")
    candidate.load_weights(dict(reference.state_dict()))
    parameters = [
        parameter
        for module in candidate.modules()
        if isinstance(module, h3.Linear)
        for parameter in module.parameters(recurse=False)
    ]
    assert parameters and all(p.device.type == "meta" for p in parameters)


def _copy_golden_parameters_to_hf(
    reference: nn.Module,
    target: h3.MiniMaxH3Transformer3DModel,
) -> None:
    """Reverse-map deterministic TRT weights into the Diffusers parameter layout."""
    reference_parameters = dict(reference.named_parameters())
    with torch.no_grad():
        for name, parameter in target.named_parameters():
            if name.endswith("attn.qkv_proj.weight"):
                prefix = name.removesuffix("qkv_proj.weight")
                query, key, value = parameter.chunk(3)
                for projection, source in zip(
                    ("to_q", "to_k", "to_v"),
                    (query, key, value),
                    strict=True,
                ):
                    reference_parameters[f"{prefix}{projection}.weight"].copy_(source)
            elif name.endswith("ff.gate_up_proj.weight"):
                gate, up = parameter.chunk(2)
                reference_parameters[
                    name.replace("gate_up_proj.weight", "net.0.proj.weight")
                ].copy_(torch.cat((up, gate)))
            elif name.endswith("ff.down_proj.weight"):
                reference_parameters[name.replace("down_proj.weight", "net.2.weight")].copy_(
                    parameter
                )
            else:
                reference_parameters[name].copy_(parameter)


@requires_cuda
def test_tiny_transformer_matches_pinned_diffusers_golden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Match Diffusers PR 14355 at abc5e9bf with no draft-package dependency."""

    def _cpu_swiglu(hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        del kwargs
        gate, up = hidden_states.chunk(2, dim=-1)
        return F.silu(gate) * up

    monkeypatch.setattr(
        gated_mlp_module,
        "swiglu",
        _cpu_swiglu,
    )
    model = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(num_layers=1, num_refiner_layers=1)
    ).to("cuda")
    _initialize_diffusers_golden_weights(model)

    actual = model(**_diffusers_golden_inputs("cuda"))
    expected_video = torch.tensor(
        [[[-0.1232801974, -0.1542745978], [-0.0780100822, 0.0215485524]]], device="cuda"
    )
    expected_audio = torch.tensor([[[0.1819977611, 0.1006751955, -0.1606836915]]], device="cuda")

    torch.testing.assert_close(actual.sample, expected_video, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(
        actual.audio_sample,
        expected_audio,
        rtol=2e-2,
        atol=2e-3,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_pinned_diffusers_golden_matches_live_hf_reference() -> None:
    parity_config = _TINY_CONFIG | {"num_layers": 1, "num_refiner_layers": 1}
    reference = HFMiniMaxH3Transformer3DModel(**parity_config)
    # pyrefly: ignore [missing-argument]
    reference = reference.to(device="cuda", dtype=torch.bfloat16)
    for module_name in (
        "proj_in",
        "audio_proj_in",
        "time_embedder",
        "rope",
        "proj_out",
        "audio_proj_out",
    ):
        getattr(reference, module_name).to(torch.float32)

    target = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(num_layers=1, num_refiner_layers=1)
    ).to("cuda")
    _initialize_diffusers_golden_weights(target)
    _copy_golden_parameters_to_hf(reference, target)
    inputs = {name: tensor.to("cuda") for name, tensor in _diffusers_golden_inputs().items()}

    reference_inputs = dict(inputs)
    reference_inputs["timestep"] = reference_inputs.pop("conditioning_timesteps")
    expected = reference(**reference_inputs)
    actual = target(**inputs)
    golden_video = torch.tensor(
        [[[-0.1232801974, -0.1542745978], [-0.0780100822, 0.0215485524]]],
        device="cuda",
    )
    golden_audio = torch.tensor(
        [[[0.1819977611, 0.1006751955, -0.1606836915]]],
        device="cuda",
    )
    torch.testing.assert_close(expected.sample, golden_video, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(
        expected.audio_sample,
        golden_audio,
        rtol=2e-2,
        atol=2e-3,
    )
    torch.testing.assert_close(actual.sample, expected.sample, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        actual.audio_sample,
        expected.audio_sample,
        rtol=2e-2,
        atol=2e-2,
    )


@requires_cuda
def test_ref2va_bf16_matches_diffusers_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    # Different audio projection row counts can cause different TF32 rounding.
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    config = _make_model_config(num_layers=1, num_refiner_layers=1)
    config.extra_attrs["workflow"] = "ref2va"
    target = h3.MiniMaxH3Transformer3DModel(config).to("cuda")
    _initialize_diffusers_golden_weights(target)
    reference = MiniMaxH3Transformer3DModel(
        **(_TINY_CONFIG | {"num_layers": 1, "num_refiner_layers": 1})
    )
    # pyrefly: ignore [missing-argument]
    reference = reference.to(device="cuda", dtype=torch.bfloat16)
    for name in ("proj_in", "audio_proj_in", "time_embedder", "rope", "proj_out", "audio_proj_out"):
        getattr(reference, name).to(torch.float32)
    _copy_golden_parameters_to_hf(reference, target)
    inputs = {name: tensor.to("cuda") for name, tensor in _diffusers_golden_inputs().items()}
    reference_inputs = dict(inputs)
    reference_inputs["timestep"] = reference_inputs.pop("conditioning_timesteps")
    with torch.inference_mode():
        expected = reference(**reference_inputs)
        actual = target(**inputs)
    torch.testing.assert_close(actual.sample, expected.sample, rtol=0, atol=1e-6)
    torch.testing.assert_close(actual.audio_sample, expected.audio_sample, rtol=0, atol=1e-6)


@pytest.mark.parametrize("workflow", ["fl2va", "ref2va"])
def test_workflows_use_per_head_qk_norm(workflow: str) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.norm import (
        PerHeadRMSNorm,
        RMSNorm,
    )

    config = _make_model_config(num_layers=1, num_refiner_layers=1)
    config.extra_attrs["workflow"] = workflow
    model = h3.MiniMaxH3Transformer3DModel(config)
    assert type(model.norm_out.norm) is RMSNorm
    assert type(model.token_refiner.final_norm) is RMSNorm
    blocks = [*model.transformer_blocks, *model.token_refiner.refiner_blocks]
    for block in blocks:
        assert type(block.norm1) is RMSNorm
        assert type(block.norm2) is RMSNorm
        assert isinstance(block.attn.norm_q, PerHeadRMSNorm)
        assert isinstance(block.attn.norm_k, PerHeadRMSNorm)


def test_ref2va_norm_initialization_supports_deferred_weight_loading() -> None:
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    config = _make_model_config()
    config.extra_attrs["workflow"] = "ref2va"
    config.skip_create_weights_in_init = True
    with MetaInitMode():
        model = h3.MiniMaxH3Transformer3DModel(config)
    for module in model.modules():
        if isinstance(module, h3.RMSNorm):
            assert module.weight.device.type != "meta"
            torch.testing.assert_close(module.weight, torch.ones_like(module.weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="uses the CUDA op")
def test_provider_failure_propagates_without_permanent_latch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def fail(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(1)
        raise RuntimeError("test JIT failure")

    monkeypatch.setattr(ffn_swiglu_module, "quack_gate_up_swiglu", fail)
    gen = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn((3, 32), dtype=torch.bfloat16, device="cuda", generator=gen)
    weight = torch.randn((32, 32), dtype=torch.bfloat16, device="cuda", generator=gen)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="test JIT failure"):
            ffn_swiglu_module.h3_gate_up_swiglu(x, weight)
    assert len(calls) == 2


def _ff_modules(model: h3.MiniMaxH3Transformer3DModel) -> list[nn.Module]:
    return [block.ff for block in model.token_refiner.refiner_blocks] + [
        block.ff for block in model.transformer_blocks
    ]


def test_bf16_configuration_opts_into_the_fused_swiglu_epilogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model decides once: on for BF16 on every block, off for quantized configurations."""
    monkeypatch.setattr(ffn_swiglu_module, "gate_up_swiglu_quack_available", lambda: True)
    bf16 = h3.MiniMaxH3Transformer3DModel(_make_model_config(num_layers=2, num_refiner_layers=1))
    assert len(_ff_modules(bf16)) == 3
    assert all(ff.fuse_bf16_gate_up_swiglu for ff in _ff_modules(bf16))
    for config in (
        _make_dynamic_fp8_model_config(num_layers=1, num_refiner_layers=1),
        _make_dynamic_nvfp4_model_config(num_layers=1, num_refiner_layers=1),
    ):
        assert not any(
            ff.fuse_bf16_gate_up_swiglu
            for ff in _ff_modules(h3.MiniMaxH3Transformer3DModel(config))
        )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and get_sm_version() in (100, 103)),
    reason="needs an SM100/SM103 GPU",
)
def test_bf16_blocks_run_the_fused_swiglu_epilogue(monkeypatch: pytest.MonkeyPatch) -> None:
    """With eligible shapes every refiner and transformer block's FFN takes the fused op once."""
    assert ffn_swiglu_module.gate_up_swiglu_quack_available(), "QuACK gemm_act is required"
    model = h3.MiniMaxH3Transformer3DModel(
        _make_model_config(num_layers=2, num_refiner_layers=1, **_NVFP4_SHAPES)
    ).to("cuda")
    _initialize_weights(model, scale=0.1)
    provider = ffn_swiglu_module.quack_gate_up_swiglu
    completed_calls = 0

    def tracked(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        nonlocal completed_calls
        result = provider(x, weight)
        completed_calls += 1
        return result

    monkeypatch.setattr(ffn_swiglu_module, "quack_gate_up_swiglu", tracked)
    hidden_states = torch.randn(7, 32, dtype=torch.bfloat16, device="cuda")
    blocks = _ff_modules(model)
    assert len(blocks) == 3
    with torch.inference_mode():
        for expected_calls, ff in enumerate(blocks, start=1):
            ff(hidden_states)
            assert completed_calls == expected_calls, "QuACK GEMM did not complete for this block"
    torch.cuda.synchronize()


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("sequence_length", [1, 7, 8, 9, 16])
@pytest.mark.parametrize("backend", ["VANILLA", "TRTLLM", "FLASHINFER"])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_ulysses_refiner_masks_padding_and_restores_sequence(
    world_size: int,
    sequence_length: int,
    backend: str,
    inference_mode: bool,
) -> None:
    hidden = torch.arange(2 * sequence_length * 4, dtype=torch.float32).reshape(
        2, sequence_length, 4
    )
    padded_length = ((sequence_length + world_size - 1) // world_size) * world_size
    expected_padded = F.pad(hidden, (0, 0, 0, padded_length - sequence_length))
    expected_mask = torch.arange(padded_length).expand(2, -1) < sequence_length
    for rank in range(world_size):

        class RankSharder:
            size = world_size
            row_multiple = world_size

            def begin(self, batch_size, seq_len):
                pass

            def shard(self, tensor, dim):
                assert dim == 1
                torch.testing.assert_close(tensor, expected_padded)
                return tensor.chunk(world_size, dim=dim)[rank]

            def gather(self, tensor, dim, unpad_to):
                assert dim == 1 and unpad_to == sequence_length
                torch.testing.assert_close(
                    tensor, (expected_padded + 1).chunk(world_size, dim=1)[rank]
                )
                return (expected_padded + 1)[:, :unpad_to]

        class MaskedBlock(nn.Module):
            def forward(self, tensor, key_padding_mask, valid_seq_len, *, step_context):
                assert step_context is None
                if backend == "TRTLLM":
                    assert valid_seq_len == (
                        sequence_length if padded_length != sequence_length else None
                    )
                    assert key_padding_mask is None
                else:
                    assert valid_seq_len is None
                    if padded_length == sequence_length:
                        assert key_padding_mask is None
                    else:
                        torch.testing.assert_close(key_padding_mask, expected_mask)
                        assert not key_padding_mask.is_inference()
                        assert key_padding_mask._version >= 0
                return tensor + 1

        refiner = h3.MiniMaxH3TokenRefiner.__new__(h3.MiniMaxH3TokenRefiner)
        nn.Module.__init__(refiner)
        refiner._padding_delivery = (
            H3PaddingDelivery.HOST_PREFIX if backend == "TRTLLM" else H3PaddingDelivery.MASK
        )
        refiner._takes_step_context = False
        refiner.sharder = RankSharder()
        refiner.refiner_blocks = nn.ModuleList([MaskedBlock()])
        refiner.final_norm = nn.Identity()
        with torch.inference_mode(inference_mode):
            torch.testing.assert_close(refiner(hidden), hidden + 1)


@requires_cuda
@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("existing_padding", [False, True])
@pytest.mark.parametrize("backend", ["VANILLA", "TRTLLM", "FLASHINFER"])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_ulysses_forward_aligns_metadata_and_unpads_outputs(
    world_size: int,
    existing_padding: bool,
    backend: str,
    inference_mode: bool,
) -> None:
    """Exercise each rank's H3 forward; emulate only the collective transport."""
    model = h3.MiniMaxH3Transformer3DModel(_make_model_config()).to("cuda")
    _initialize_weights(model)
    inputs = _model_inputs("cuda")
    if existing_padding:
        inputs["token_tags"] = F.pad(inputs["token_tags"], (0, 1), value=-1)
        inputs["timestep_indices"] = F.pad(inputs["timestep_indices"], (0, 1))
        inputs["position_ids"] = F.pad(inputs["position_ids"], (0, 0, 0, 1))
    sequence_length = inputs["token_tags"].numel()
    baseline_packed = []
    handle = model.norm_out.register_forward_hook(
        lambda module, args, output: baseline_packed.append(output.detach().clone())
    )
    expected = model(**inputs)
    handle.remove()
    # A sharded rank projects its normed rows with both output heads; the ranks gather that.
    baseline_projected = torch.cat(
        [head(baseline_packed[0].float()) for head in (model.proj_out, model.audio_proj_out)],
        dim=-1,
    )
    padded_length = ((sequence_length + world_size - 1) // world_size) * world_size
    pad = padded_length - sequence_length
    full_indices = F.pad(
        (inputs["timestep_indices"] * 3 + inputs["token_tags"].clamp(min=0)).to(torch.int32),
        (0, pad),
    )
    full_timesteps = F.pad(inputs["timestep_indices"], (0, pad))
    full_mask = F.pad(inputs["token_tags"] >= 0, (0, pad), value=False).unsqueeze(0)
    cos, sin = model.rope(inputs["position_ids"])
    full_rope = (F.pad(cos, (0, 0, 0, pad), value=1), F.pad(sin, (0, 0, 0, pad), value=0))

    for rank in range(world_size):

        class RankSharder:
            size = world_size
            row_multiple = world_size

            def begin(self, batch_size, seq_len):
                pass

            def shard(self, tensor, dim):
                assert tensor.shape[dim] == padded_length
                return tensor.chunk(world_size, dim=dim)[rank]

            def shard_rope(self, rope, seq_len, seq_dim):
                assert seq_len == padded_length and seq_dim == 0
                return tuple(self.shard(t, seq_dim) for t in rope)

            def gather(self, tensor, dim, unpad_to):
                assert dim == 1 and unpad_to == sequence_length
                offset = rank * (padded_length // world_size)
                valid = max(0, min(tensor.shape[1], sequence_length - offset))
                torch.testing.assert_close(
                    tensor[:, :valid],
                    baseline_projected[:, offset : offset + valid],
                    rtol=2e-2,
                    atol=2e-3,
                )
                return baseline_projected

        class CaptureBlock(nn.Module):
            def forward(
                self,
                hidden_states,
                temb,
                adaln_indices,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len=None,
            ):
                torch.testing.assert_close(adaln_indices, full_indices.chunk(world_size)[rank])
                for actual, expected_rope in zip(rotary_emb, full_rope):
                    torch.testing.assert_close(actual, expected_rope.chunk(world_size)[rank])
                if backend == "TRTLLM":
                    assert valid_seq_len == (
                        int(full_mask.sum().item()) if pad or existing_padding else None
                    )
                    assert key_padding_mask is None
                elif pad or existing_padding:
                    torch.testing.assert_close(key_padding_mask, full_mask)
                    assert not key_padding_mask.is_inference()
                    assert key_padding_mask._version >= 0
                else:
                    assert key_padding_mask is None
                return hidden_states

        def check_norm_indices(module, args):
            torch.testing.assert_close(args[2], full_timesteps.chunk(world_size)[rank])

        model._padding_delivery = (
            H3PaddingDelivery.HOST_PREFIX if backend == "TRTLLM" else H3PaddingDelivery.MASK
        )
        model.sharder = RankSharder()
        model.sharder.rank = rank
        model.transformer_blocks = nn.ModuleList([CaptureBlock()])
        handle = model.norm_out.register_forward_pre_hook(check_norm_indices)
        with torch.inference_mode(inference_mode):
            actual = model(**inputs)
        handle.remove()
        # After the gather the outputs are copies of the gathered rows, so un-padding, the
        # channel split and the row selection stay pinned exactly.
        channels = expected.sample.shape[-1]
        assert torch.equal(
            actual.sample,
            baseline_projected[..., :channels].index_select(1, inputs["video_indices"]),
        )
        assert torch.equal(
            actual.audio_sample,
            baseline_projected[..., channels:].index_select(1, inputs["audio_indices"]),
        )
        # The heads project all rows here and the video or audio rows alone on one rank, and a
        # GEMM may round a row differently when its call holds other rows.
        torch.testing.assert_close(actual.sample, expected.sample, rtol=0, atol=5e-4)
        torch.testing.assert_close(actual.audio_sample, expected.audio_sample, rtol=0, atol=5e-4)


def test_refiner_rejects_padding_without_mask_support() -> None:
    refiner = h3.MiniMaxH3TokenRefiner.__new__(h3.MiniMaxH3TokenRefiner)
    nn.Module.__init__(refiner)
    refiner._padding_delivery = H3PaddingDelivery.NONE
    refiner.sharder = SimpleNamespace(size=2, row_multiple=2, begin=lambda *_: None)
    with pytest.raises(NotImplementedError, match="key_padding_mask"):
        refiner(torch.zeros(1, 3, 4))


@requires_cuda
@pytest.mark.parametrize("backend", ["FA4", "TRTLLM", "DECO"])
def test_prefix_backend_rejects_interior_padding(backend: str, require_deco_kernels) -> None:
    if not _sm_at_least(10):
        pytest.skip("FA4 requires SM100 or newer")
    if backend == "FA4":
        assert FA4_AVAILABLE
    if backend == "DECO":
        require_deco_kernels()
    config = _make_model_config(num_layers=1, num_refiner_layers=1, attention_head_dim=128)
    config.attention = _attention_config(backend)
    if backend == "TRTLLM":
        config.attention_metadata_state = create_attention_metadata_state()
    model = h3.MiniMaxH3Transformer3DModel(config).to("cuda").eval()
    _initialize_weights(model)
    inputs = _model_inputs("cuda")
    inputs["token_tags"] = torch.tensor([1, -1, 2, 0], device="cuda")
    with torch.inference_mode(), pytest.raises(NotImplementedError, match="trailing"):
        model(**inputs)


class _RecordingAsyncUlysses(H3UlyssesAttention):
    """Stands in for an async UlyssesAttention: runs the three closures and returns Q."""

    heads_first = False

    def __init__(self) -> None:
        self.captured: dict[str, object] = {}

    def forward_async(self, compute_q, compute_k, compute_v, **kwargs: object) -> torch.Tensor:
        self.captured.update(q=compute_q(), k=compute_k(), v=compute_v(), kwargs=kwargs)
        return self.captured["q"]


def _make_ulysses_config(async_ulysses: bool) -> DiffusionModelConfig:
    config = _make_model_config()
    config.visual_gen_mapping = SimpleNamespace(ulysses_size=2, cp_size=1, ring_size=1, cfg_size=1)
    config.parallel = ParallelConfig(ulysses_size=2, async_ulysses=async_ulysses)
    return config


@pytest.mark.parametrize("peer_write", [True, False, None])
def test_attention_passes_ulysses_peer_write_to_the_wrapper(
    monkeypatch: pytest.MonkeyPatch, peer_write: bool | None
) -> None:
    """pipeline_config["ulysses_peer_write"] reaches the Ulysses wrapper; unset means True."""
    seen: list[bool] = []
    monkeypatch.setattr(
        attention_module,
        "wrap_parallel_attention",
        lambda attn, **kwargs: seen.append(kwargs["peer_write"]) or attn,
    )
    config = _make_ulysses_config(async_ulysses=False)
    if peer_write is not None:
        config.extra_attrs["ulysses_peer_write"] = peer_write
    h3.MiniMaxH3Attention(
        hidden_size=12,
        num_attention_heads=2,
        attention_head_dim=8,
        qk_norm_eps=1e-5,
        model_config=config,
        layer_idx=0,
        module_name="test.attn",
    )
    assert seen == [peer_write is not False]


def test_attention_keeps_fused_qkv_without_async_ulysses() -> None:
    attention = h3.MiniMaxH3Attention(
        hidden_size=12,
        num_attention_heads=2,
        attention_head_dim=8,
        qk_norm_eps=1e-5,
        model_config=_make_model_config(),
        layer_idx=0,
        module_name="test.attn",
    )
    assert attention.qkv_mode is QKVMode.FUSE_QKV
    assert not attention.use_async_ulysses


def test_async_ulysses_projections_match_the_sync_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The async closures apply the per-head norm and partial RoPE to Q and K only, like forward."""
    recorder = _RecordingAsyncUlysses()
    monkeypatch.setattr(
        attention_module,
        "wrap_parallel_attention",
        lambda attn, **kwargs: recorder if kwargs["async_ulysses"] else attn,
    )
    kwargs = dict(
        hidden_size=12, num_attention_heads=2, attention_head_dim=8, qk_norm_eps=1e-5, layer_idx=0
    )
    asynchronous = h3.MiniMaxH3Attention(
        model_config=_make_ulysses_config(async_ulysses=True), module_name="async.attn", **kwargs
    )
    synchronous = h3.MiniMaxH3Attention(
        model_config=_make_ulysses_config(async_ulysses=False), module_name="sync.attn", **kwargs
    )
    assert asynchronous.qkv_mode is QKVMode.SEPARATE_QKV and asynchronous.use_async_ulysses
    assert synchronous.qkv_mode is QKVMode.FUSE_QKV and not synchronous.use_async_ulysses
    _initialize_weights(asynchronous)
    _initialize_weights(synchronous)
    with torch.no_grad():
        synchronous.qkv_proj.weight.copy_(
            torch.cat(
                [asynchronous.to_q.weight, asynchronous.to_k.weight, asynchronous.to_v.weight]
            )
        )
        synchronous.to_out[0].weight.copy_(asynchronous.to_out[0].weight)
    sync_inputs: dict[str, torch.Tensor] = {}

    def _identity_attention(query, key, value, **attn_kwargs):
        sync_inputs.update(q=query, k=key, v=value, kwargs=attn_kwargs)
        return query

    synchronous._attn_impl = _identity_attention
    hidden_states = torch.randn(1, 3, 12, dtype=torch.bfloat16)
    rotary_emb = h3.MiniMaxH3RotaryPosEmbed(rope_freq_dim=1)(
        torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    )
    mask = torch.tensor([[True, True, False]])

    async_out = asynchronous(hidden_states, rotary_emb, key_padding_mask=mask, valid_seq_len=2)
    sync_out = synchronous(hidden_states, rotary_emb, key_padding_mask=mask, valid_seq_len=2)

    for name in ("q", "k", "v"):
        torch.testing.assert_close(
            recorder.captured[name].flatten(2), sync_inputs[name], rtol=0, atol=0
        )
    assert recorder.captured["kwargs"]["key_padding_mask"] is mask
    assert recorder.captured["kwargs"]["valid_seq_len"] == 2
    assert sync_inputs["kwargs"]["valid_seq_len"] == 2
    torch.testing.assert_close(async_out, sync_out, rtol=0, atol=0)


def test_load_weights_accepts_diffusers_layout_with_async_ulysses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The separate to_q / to_k / to_v modules load straight from the checkpoint's keys."""
    monkeypatch.setattr(attention_module, "wrap_parallel_attention", lambda attn, **kwargs: attn)
    config = _make_model_config(num_layers=1, num_refiner_layers=1)
    config.visual_gen_mapping = SimpleNamespace(
        ulysses_size=2,
        cp_size=1,
        ring_size=1,
        cfg_size=1,
        seq_size=2,
        seq_rank=0,
        seq_group=lambda: object(),
    )
    config.parallel = ParallelConfig(ulysses_size=2, async_ulysses=True)
    model = h3.MiniMaxH3Transformer3DModel(config)
    attention_modules = [m for m in model.modules() if isinstance(m, h3.MiniMaxH3Attention)]
    assert attention_modules and all(m.use_async_ulysses for m in attention_modules)

    # The released Diffusers layout: to_q / to_k / to_v (no qkv_proj) and ff.net.{0.proj,2}
    # with SwiGLU stored as [up, gate].
    checkpoint: dict[str, torch.Tensor] = {}
    expected: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        value = torch.randn_like(value) if value.is_floating_point() else value.clone()
        expected[name] = value
        if ".ff.gate_up_proj." in name:
            gate, up = value.chunk(2, dim=0)
            checkpoint[name.replace(".ff.gate_up_proj.", ".ff.net.0.proj.")] = torch.cat((up, gate))
        elif ".ff.down_proj." in name:
            checkpoint[name.replace(".ff.down_proj.", ".ff.net.2.")] = value
        else:
            checkpoint[name] = value
    assert not any("qkv_proj" in key for key in checkpoint)
    assert any(key.endswith("attn.to_k.weight") for key in checkpoint)

    model.load_weights(checkpoint)

    # Every parameter, including the re-ordered gate_up_proj and the renamed down_proj.
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, expected[name].to(parameter.dtype), rtol=0, atol=0)


def _make_static_model_config(
    quant_algo: QuantAlgo = QuantAlgo.NVFP4,
    exclude_modules: list[str] | None = None,
    **overrides: object,
) -> DiffusionModelConfig:
    """A pre-quantized checkpoint: neither weights nor activations are quantized at load."""
    return _make_model_config(
        quant_config=QuantConfig(quant_algo=quant_algo, exclude_modules=exclude_modules),
        dynamic_weight_quant=False,
        **(_NVFP4_SHAPES | {"num_layers": 1, "num_refiner_layers": 1} | overrides),
    )


def _checkpoint_linear_names(model: h3.MiniMaxH3Transformer3DModel) -> list[str]:
    """Checkpoint names of every quantized family Linear, in module order."""
    return [
        member
        for name, module in model.named_modules()
        if isinstance(module, h3.Linear) and module.has_any_quant
        for member in model._checkpoint_linear_names(name)
    ]


@pytest.mark.parametrize("quant_algo", [QuantAlgo.NVFP4, QuantAlgo.FP8])
def test_transformer_accepts_pre_quantized_checkpoints(quant_algo: QuantAlgo) -> None:
    model = h3.MiniMaxH3Transformer3DModel(_make_static_model_config(quant_algo))

    linears = [m for m in model.modules() if isinstance(m, h3.Linear)]
    assert linears and all(m.quant_algo == quant_algo for m in linears)


def test_static_nvfp4_projection_uses_checkpoint_activation_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A calibrated input_scale selects the static activation path; its absence does not."""
    monkeypatch.setattr(
        projection_weights,
        "pack_nvfp4_weight_scales",
        lambda scales: torch.zeros(128 * 4, dtype=torch.uint8),
    )
    config = _make_static_model_config()
    name = "proj"
    weights = {
        f"{name}.weight": torch.zeros(32, 16, dtype=torch.uint8),
        f"{name}.weight_scale": torch.ones(32, 2, dtype=torch.float32),
        f"{name}.weight_scale_2": torch.tensor(0.5),
    }
    projection = h3.Linear(
        32, 32, bias=False, dtype=torch.bfloat16, quant_config=config.quant_config
    )
    assert not projection.has_static_input_scale

    assert projection.load_checkpoint(name, weights, config) == []
    assert not projection.has_static_input_scale

    weights[f"{name}.input_scale"] = torch.tensor(0.25)
    assert projection.load_checkpoint(name, weights, config) == []
    assert projection.has_static_input_scale
    torch.testing.assert_close(projection.input_scale, torch.tensor([4.0]))
    torch.testing.assert_close(projection.alpha, torch.tensor([0.125]))

    projection.disable_quantization()
    assert not projection.has_static_input_scale


@pytest.mark.parametrize(
    ("with_input_scale", "force_dynamic", "static"),
    [(True, False, True), (False, False, False), (True, True, False)],
    ids=["calibrated", "no_checkpoint_scale", "forced_dynamic"],
)
def test_static_nvfp4_forward_passes_the_checkpoint_activation_scale(
    monkeypatch: pytest.MonkeyPatch, with_input_scale: bool, force_dynamic: bool, static: bool
) -> None:
    """The GEMM gets the calibrated scale and alpha only when the checkpoint has one."""
    monkeypatch.setattr(
        projection_weights,
        "pack_nvfp4_weight_scales",
        lambda scales: torch.zeros(128 * 4, dtype=torch.uint8),
    )
    calls = {}

    def quantize(x, scale, block):
        calls["scale"] = torch.as_tensor(scale).float().reshape(())
        return x, None

    def gemm(q, weight, sf, weight_scale, alpha, dtype, *rest):
        calls["alpha"] = torch.as_tensor(alpha).float().reshape(())
        return torch.zeros(q.shape[0], 32, dtype=dtype)

    monkeypatch.setattr(linear_strategies, "tunable_fp4_quantize", quantize)
    monkeypatch.setattr(linear_strategies, "nvfp4_gemm", gemm)
    config = _make_static_model_config()
    name = "proj"
    weights = {
        f"{name}.weight": torch.zeros(32, 16, dtype=torch.uint8),
        f"{name}.weight_scale": torch.ones(32, 2, dtype=torch.float32),
        f"{name}.weight_scale_2": torch.tensor(0.5),
    }
    if with_input_scale:
        weights[f"{name}.input_scale"] = torch.tensor(0.25)
    projection = h3.Linear(
        32,
        32,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=config.quant_config,
        force_dynamic_quantization=force_dynamic,
    )
    assert projection.load_checkpoint(name, weights, config) == []

    hidden_states = torch.full((2, 32), 2.0, dtype=torch.bfloat16)
    hidden_states[0, 0] = -8.0
    assert projection(hidden_states).shape == (2, 32)

    if static:
        expected_scale, expected_alpha = 4.0, 0.125
    else:
        expected_scale = 448.0 * 6.0 / 8.0
        expected_alpha = 8.0 / (448.0 * 6.0) * 0.5
    torch.testing.assert_close(calls["scale"], torch.tensor(expected_scale))
    torch.testing.assert_close(calls["alpha"], torch.tensor(expected_alpha))


@pytest.mark.parametrize("quant_algo", [QuantAlgo.NVFP4, QuantAlgo.FP8])
def test_static_projection_rejects_a_high_precision_checkpoint(quant_algo: QuantAlgo) -> None:
    """A pre-quantized serving config never casts BF16 weights into a quantized layout."""
    config = _make_static_model_config(quant_algo)
    projection = h3.Linear(
        32, 32, bias=False, dtype=torch.bfloat16, quant_config=config.quant_config
    )
    weights = {"proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16)}

    with pytest.raises(ValueError, match="holds no quantized weight for proj"):
        projection.load_checkpoint("proj", weights, config)


def test_feed_forward_remap_shares_per_module_scales() -> None:
    """Row tensors split into up and gate; per-module scalars go to both halves."""
    prefix = "transformer_blocks.0.ff."
    remapped = remap_feed_forward_weights(
        {
            f"{prefix}net.0.proj.weight": torch.arange(8.0).reshape(4, 2),
            f"{prefix}net.0.proj.weight_scale": torch.arange(4.0).reshape(4, 1),
            f"{prefix}net.0.proj.weight_scale_2": torch.tensor(3.0),
            f"{prefix}net.0.proj.input_scale": torch.tensor([2.0]),
            f"{prefix}net.2.input_scale": torch.tensor(5.0),
        }
    )

    torch.testing.assert_close(remapped[f"{prefix}up.weight"], torch.arange(4.0).reshape(2, 2))
    torch.testing.assert_close(
        remapped[f"{prefix}gate.weight"], torch.arange(4.0, 8.0).reshape(2, 2)
    )
    torch.testing.assert_close(remapped[f"{prefix}gate.weight_scale"], torch.tensor([[2.0], [3.0]]))
    for half in ("gate", "up"):
        torch.testing.assert_close(remapped[f"{prefix}{half}.weight_scale_2"], torch.tensor(3.0))
        torch.testing.assert_close(remapped[f"{prefix}{half}.input_scale"], torch.tensor([2.0]))
    torch.testing.assert_close(remapped[f"{prefix}down_proj.input_scale"], torch.tensor(5.0))


def test_partial_exclusion_of_a_fused_linear_is_rejected() -> None:
    config = _make_model_config(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.NVFP4,
            exclude_modules=["transformer_blocks.0.attn.to_q"],
        ),
        dynamic_weight_quant=False,
        **(_NVFP4_SHAPES | {"num_layers": 1, "num_refiner_layers": 1}),
    )

    with pytest.raises(ValueError, match="only part of the fused Linear"):
        h3.MiniMaxH3Transformer3DModel(config)


@pytest.mark.parametrize("quant_algo", [QuantAlgo.NVFP4, QuantAlgo.FP8])
@pytest.mark.parametrize("deferred", [False, True])
def test_static_load_weights_preserves_checkpoint_layouts(
    monkeypatch: pytest.MonkeyPatch, deferred: bool, quant_algo: QuantAlgo
) -> None:
    """Load a complete Diffusers checkpoint, including fused weights and calibrated scales."""
    pack_scales = projection_weights.pack_nvfp4_weight_scales.reference
    monkeypatch.setattr(projection_weights, "pack_nvfp4_weight_scales", pack_scales)
    names = _checkpoint_linear_names(h3.MiniMaxH3Transformer3DModel(_make_static_model_config()))
    # The checkpoint's ignore list: top-level projections and the feed-forward Linears.
    ignore = [name for name in names if "." not in name or ".ff." in name]
    assert any("." not in name for name in ignore) and any(".ff." in name for name in ignore)
    config = _make_static_model_config(quant_algo, exclude_modules=ignore)
    config.skip_create_weights_in_init = deferred
    model = h3.MiniMaxH3Transformer3DModel(config)
    checkpoint: dict[str, torch.Tensor] = {}
    expected_weights: dict[str, torch.Tensor] = {}
    expected_biases: dict[str, torch.Tensor] = {}
    precisions = set()
    for name, module in model.named_modules():
        if not isinstance(module, h3.Linear):
            for key, param in module.named_parameters(recurse=False):
                checkpoint[f"{name}.{key}"] = torch.full_like(param, 0.125)
            continue
        precisions.add(module.quant_algo)
        members = model._checkpoint_linear_names(name)
        rows = module.out_features // len(members)
        cols = module.in_features // 2 if module.has_nvfp4 else module.in_features
        dtype = (
            torch.uint8
            if module.has_nvfp4
            else torch.float8_e4m3fn
            if module.has_fp8_qdq
            else module.dtype
        )
        weights, biases = [], []
        for index, member in enumerate(members):
            value = (
                (torch.arange(rows).unsqueeze(1) + torch.arange(cols).unsqueeze(0) + index) % 7
            ).to(dtype)
            checkpoint[f"{member}.weight"] = value
            weights.append(value)
            if module.has_bias:
                bias = (torch.arange(rows) % 7).to(module.dtype)
                checkpoint[f"{member}.bias"] = bias
                biases.append(bias)
            if module.has_nvfp4:
                checkpoint[f"{member}.weight_scale"] = torch.ones(
                    rows, module.in_features // 16, dtype=torch.float8_e4m3fn
                )
                checkpoint[f"{member}.weight_scale_2"] = torch.tensor(0.5)
                checkpoint[f"{member}.input_scale"] = torch.tensor(0.25)
            elif module.has_fp8_qdq:
                checkpoint[f"{member}.weight_scale"] = torch.tensor(0.5)
                checkpoint[f"{member}.input_scale"] = torch.tensor(0.25)
        expected = torch.cat(weights)
        if name.endswith(".gate_up_proj"):
            up, gate = expected.chunk(2)
            expected = torch.cat((gate, up))
        expected_weights[name] = expected
        if biases:
            expected_bias = torch.cat(biases)
            if name.endswith(".gate_up_proj"):
                up, gate = expected_bias.chunk(2)
                expected_bias = torch.cat((gate, up))
            expected_biases[name] = expected_bias

    assert precisions == {None, quant_algo}
    model.load_weights(checkpoint)

    for name, module in model.named_modules():
        if not isinstance(module, h3.Linear):
            for key, param in module.named_parameters(recurse=False):
                torch.testing.assert_close(param, checkpoint[f"{name}.{key}"], rtol=0, atol=0)
            continue
        assert module.weight.dtype == expected_weights[name].dtype
        torch.testing.assert_close(
            module.weight.float(), expected_weights[name].float(), rtol=0, atol=0
        )
        if module.has_bias:
            torch.testing.assert_close(module.bias, expected_biases[name], rtol=0, atol=0)
        if module.has_nvfp4:
            assert module.has_static_input_scale
            torch.testing.assert_close(module.input_scale, torch.tensor([4.0]))
            torch.testing.assert_close(module.alpha, torch.tensor([0.125]))
            scales = torch.ones(
                module.out_features, module.in_features // 16, dtype=torch.float8_e4m3fn
            )
            torch.testing.assert_close(module.weight_scale, pack_scales(scales), rtol=0, atol=0)
        elif module.has_fp8_qdq:
            torch.testing.assert_close(module.weight_scale, torch.tensor(0.5))
            torch.testing.assert_close(module.input_scale, torch.tensor(0.25))
