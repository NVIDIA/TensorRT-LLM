# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 pipeline tests: CPU cases are marked cpu_only; the rest run end to end on a GPU."""

import copy
import gc
import io
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import PIL.Image
import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from flux3_test_utils import (
    LATENT_CHANNELS,
    TEXT_DIM,
    diffusers_weights,
    load_gpu_pipeline,
    lora_adapter,
    patch_text_encoder_load,
    tiny_config,
    tiny_vae,
    use_fake_text_encoder,
    write_checkpoint,
    write_gpu_checkpoint,
    write_lora,
)

from tensorrt_llm._torch.attention.backends.fmha.prims_ts_block_sparse import PrimsTSBlockSparseFmha
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

# Importing the models package registers every pipeline.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.attention.backends import trtllm as visual_trtllm
from tensorrt_llm._torch.visual_gen.attention.backends.sparse.sol.backend import SOLTrtllmAttention
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    HIDDEN_STATE_LAYERS,
    MAX_REFERENCES,
    SCHEDULER_SHIFT,
    TEXT_MAX_TOKENS,
    WARMUP_TEXT_WINDOWS,
    Flux3DistilledPipeline,
    Flux3Pipeline,
    Flux3References,
    flux3_scheduler,
    load_reference_images,
    padded_text_length,
    preprocess_references,
    set_flux3_timesteps,
    trim_for_text,
)
from tensorrt_llm._torch.visual_gen.models.flux3.transformer_flux3 import Flux3Attention
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import (
    PIPELINE_REGISTRY,
    AutoPipeline,
    PipelineComponent,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen import VisualGen
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    CacheDiTConfig,
    CompilationConfig,
    CudaGraphConfig,
    QuantAttentionConfig,
    RuntimeLoRAConfig,
    SkipSoftmaxAttentionConfig,
    SolAttentionConfig,
    TorchCompileConfig,
    VCQuantAttentionConfig,
    VideoSparseAttentionConfig,
    VisualGenArgs,
)
from tensorrt_llm.visual_gen.params import MediaRef, VisualGenParams, validate_visual_gen_params

PIPELINES = [
    pytest.param(Flux3Pipeline, id="base"),
    pytest.param(Flux3DistilledPipeline, id="klein"),
]
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="SOL attention and VC-Attention need SM100 or SM103",
)
# The documented FLUX 3 SOL and VC-Attention recipes.
SOL_SETTINGS = dict(tau=1.0, disabled_until_timestep=0.96)
VC_SETTINGS = dict(qk_dtype="fp8", v_dtype="fp8", repair_budget=0.005)


# =============================================================================
# Helpers
# =============================================================================


def png_bytes(width: int, height: int, seed: int = 0) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)
    buffer = io.BytesIO()
    PIL.Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def config_stub(flow_map: bool = False, **overrides) -> SimpleNamespace:
    """The DiffusionPipelineConfig fields the FLUX 3 pipeline reads, set to supported values."""
    values = dict(
        primary_pretrained_config=SimpleNamespace(flow_map=flow_map, num_attention_heads=24),
        cpu_offload_config=SimpleNamespace(enable=False),
        parallel=SimpleNamespace(parallel_vae_size=1),
        cache=None,
        cache_backend=None,
        cuda_graph=SimpleNamespace(enable=False),
        attention=SimpleNamespace(sparse_attention_config=None, quant_attention_config=None),
        quant_config=SimpleNamespace(quant_algo=None),
        dynamic_weight_quant=False,
        extra_attrs={"variant": None, "warmup_text_windows": None, "prompt_upsampler_path": None},
        runtime_lora=None,
        visual_gen_mapping=None,
        torch_dtype=torch.bfloat16,
        compilation=SimpleNamespace(resolutions=None, num_frames=None),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeTransformer(torch.nn.Module):
    """Records each call and predicts a constant velocity per packed sample (1, 2, ...)."""

    def __init__(self, flow_map: bool):
        super().__init__()
        self.flow_map = flow_map
        self.content_channels = {"image": LATENT_CHANNELS, "image_cond": LATENT_CHANNELS}
        self.packed_channels = {**self.content_channels, "text": TEXT_DIM}
        self.calls, self.static_timesteps = [], []

    def prepare_static_inputs(self, *, layout, timestep=None, **inputs):
        self.static_timesteps.append(timestep)
        prepared = {"_flux3_joint_cos": torch.zeros(1), "_flux3_joint_sin": torch.zeros(1)}
        for name, lengths in layout:
            if any(lengths):
                prepared[f"_flux3_{name}_cos"] = prepared[f"_flux3_{name}_sin"] = torch.zeros(1)
                if not self.flow_map and name != "image":
                    prepared[f"_flux3_{name}_tokens"] = torch.zeros(1)
        return prepared

    def forward(self, *, layout, **inputs):
        self.calls.append({"layout": layout, **inputs})
        num_samples = len(layout[0][1])
        rows = [
            torch.full_like(chunk, i + 1)
            for i, chunk in enumerate(inputs["x_image"].chunk(num_samples))
        ]
        return {"x_image": torch.cat(rows)}


def bare_pipeline(cls=Flux3Pipeline, config=None) -> Flux3Pipeline:
    """A pipeline with no transformer, built without loading anything."""
    pipeline = cls.__new__(cls)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = config if config is not None else config_stub(cls.flow_map)
    pipeline._device = torch.device("cpu")
    pipeline._cuda_graph_runners = {}
    pipeline._is_warmup = True
    pipeline._parallel_vae_enabled = False
    pipeline._warmed_up_shapes = set()
    pipeline._warmup_reference_keys = set()
    pipeline._warmup_layouts = set()
    pipeline.transformer = pipeline.text_encoder = pipeline.vae = None
    pipeline.prompt_upsampler = None
    return pipeline


def cpu_pipeline(cls=Flux3Pipeline, config=None) -> Flux3Pipeline:
    """A CPU pipeline with a recording fake transformer and text encoder and a tiny real VAE."""
    pipeline = bare_pipeline(cls, config)
    pipeline.transformer = FakeTransformer(cls.flow_map)
    use_fake_text_encoder(pipeline)
    pipeline.vae = tiny_vae()
    pipeline.scheduler = flux3_scheduler()
    return pipeline


def make_request(
    *references: bytes, height=None, width=None, num_images_per_prompt=1, extra_params=None
):
    params = SimpleNamespace(
        image_reference=[SimpleNamespace(content=r) for r in references] or None,
        height=height,
        width=width,
        num_frames=None,
        num_images_per_prompt=num_images_per_prompt,
        negative_prompt=None,
        num_inference_steps=2,
        guidance_scale=None,
        seed=0,
        extra_params=extra_params,
        model_fields_set={name for name, size in (("height", height), ("width", width)) if size},
    )
    return SimpleNamespace(prompt=["edit this image"], params=params, prepared_inputs={})


# =============================================================================
# Registry and defaults
# =============================================================================


@pytest.mark.cpu_only
def test_pipelines_are_registered_and_listed():
    for class_name, pipeline_cls, hf_id in (
        (
            "Flux3DistilledModularPipeline",
            Flux3DistilledPipeline,
            "black-forest-labs/flux-3-image-klein",
        ),
        ("Flux3ModularPipeline", Flux3Pipeline, "black-forest-labs/flux-3-image-klein-base"),
    ):
        entry = PIPELINE_REGISTRY[class_name]
        assert entry.pipeline_cls is pipeline_cls
        assert entry.hf_ids == [hf_id]
        assert hf_id in VisualGen.supported_models()
        assert VisualGen.pipeline_config(hf_id) == {
            "variant": None,
            "warmup_text_windows": None,
            "prompt_upsampler_path": None,
        }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, expected",
    [
        pytest.param(
            Flux3Pipeline,
            {"height": 1024, "width": 1024, "num_inference_steps": 50, "guidance_scale": 3.5},
            id="base",
        ),
        pytest.param(
            Flux3DistilledPipeline,
            {"height": 1024, "width": 1024, "num_inference_steps": 16},
            id="klein",
        ),
    ],
)
def test_defaults_follow_diffusers_and_declare_no_seed(cls, expected):
    pipeline = bare_pipeline(cls)
    defaults = pipeline.default_generation_params
    assert defaults == expected
    if cls.flow_map:
        with pytest.raises(ValueError, match="guidance_scale"):
            validate_visual_gen_params(
                VisualGenParams(guidance_scale=2.0),
                declared_defaults=defaults,
                extra_param_specs=pipeline.extra_param_specs,
                ref_slot_specs=pipeline.ref_slot_specs,
            )


@pytest.mark.cpu_only
def test_reference_slot_accepts_at_most_ten_images():
    pipeline = bare_pipeline()

    def params(count: int) -> VisualGenParams:
        refs = [MediaRef(content=b"image", format="bytes") for _ in range(count)]
        return VisualGenParams(image_reference=refs or None)

    for count in (0, 1, MAX_REFERENCES):
        validate_visual_gen_params(
            params(count),
            declared_defaults=None,
            extra_param_specs={},
            ref_slot_specs=pipeline.ref_slot_specs,
        )
    with pytest.raises(ValueError, match="expected 0..10, got 11"):
        validate_visual_gen_params(
            params(MAX_REFERENCES + 1),
            declared_defaults=None,
            extra_param_specs={},
            ref_slot_specs=pipeline.ref_slot_specs,
        )
    req = make_request(*[png_bytes(32, 32, seed) for seed in range(MAX_REFERENCES)])
    pipeline.prepare_request(req)
    assert len(req.prepared_inputs["references"].images) == MAX_REFERENCES


# =============================================================================
# Construction-time rejections
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("cls", PIPELINES)
@pytest.mark.parametrize(
    "overrides, message",
    [
        pytest.param(
            dict(cpu_offload_config=SimpleNamespace(enable=True)), "CPU offloading", id="offload"
        ),
        pytest.param(
            dict(cache=SimpleNamespace(cache_backend="teacache")),
            "no teacache coefficients",
            id="teacache",
        ),
        pytest.param(
            dict(cache=CacheDiTConfig(enable_separate_cfg=True)),
            "enable_separate_cfg",
            id="cache_dit_separate_cfg",
        ),
        pytest.param(
            dict(
                runtime_lora=SimpleNamespace(path="lora"),
                visual_gen_mapping=VisualGenMapping(world_size=2, rank=0, tp_size=2),
            ),
            "runtime LoRA does not support tensor parallelism",
            id="lora_tp2",
        ),
        pytest.param(
            dict(visual_gen_mapping=VisualGenMapping(world_size=3, rank=0, ulysses_size=3)),
            "ulysses_size must be 1, 2, 4 or 8; got 3",
            id="ulysses3",
        ),
        pytest.param(
            dict(visual_gen_mapping=VisualGenMapping(world_size=12, rank=0, ulysses_size=12)),
            "ulysses_size must be 1, 2, 4 or 8; got 12",
            id="ulysses12",
        ),
        pytest.param(
            dict(visual_gen_mapping=VisualGenMapping(world_size=16, rank=0, ulysses_size=16)),
            "ulysses_size must be 1, 2, 4 or 8; got 16",
            id="ulysses16",
        ),
        pytest.param(
            dict(
                attention=SimpleNamespace(
                    sparse_attention_config=SimpleNamespace(algorithm="sol_attn"),
                    quant_attention_config=None,
                ),
                visual_gen_mapping=VisualGenMapping(world_size=2, rank=0, ulysses_size=2),
            ),
            "SOL-Attn routes 64-token blocks",
            id="sol_ulysses2",
        ),
        pytest.param(
            dict(
                attention=SimpleNamespace(
                    backend="TRTLLM",
                    sparse_attention_config=None,
                    quant_attention_config=VCQuantAttentionConfig(),
                ),
                torch_compile=SimpleNamespace(enable=False),
                visual_gen_mapping=VisualGenMapping(world_size=2, rank=0, ulysses_size=2),
            ),
            "VC-Attention tile means",
            id="vc_tile_means_ulysses2",
        ),
        pytest.param(
            dict(visual_gen_mapping=VisualGenMapping(world_size=2, rank=0, ring_size=2)),
            "Ring Attention or Attention2D",
            id="ring2",
        ),
        pytest.param(
            dict(
                visual_gen_mapping=VisualGenMapping(
                    world_size=4, rank=0, attn2d_row_size=2, attn2d_col_size=2
                )
            ),
            "Ring Attention or Attention2D",
            id="attn2d",
        ),
    ],
)
def test_unsupported_features_are_rejected_before_loading(cls, overrides, message):
    with pytest.raises(ValueError, match=message):
        cls(config_stub(cls.flow_map, **overrides))


@pytest.mark.cpu_only
def test_klein_rejects_cfg_parallelism_and_base_accepts_it():
    mapping = VisualGenMapping(world_size=2, rank=0, cfg_size=2)
    with pytest.raises(ValueError, match="cfg_size to 1"):
        Flux3DistilledPipeline(config_stub(True, visual_gen_mapping=mapping))
    Flux3Pipeline._check_pipeline_config(config_stub(False, visual_gen_mapping=mapping))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping",
    [None, VisualGenMapping(world_size=2, rank=0, ulysses_size=2)],
    ids=["single_gpu", "ulysses2"],
)
def test_runtime_lora_is_accepted_without_tensor_parallelism(mapping):
    for cls in (Flux3Pipeline, Flux3DistilledPipeline):
        config = config_stub(
            cls.flow_map, runtime_lora=SimpleNamespace(path="lora"), visual_gen_mapping=mapping
        )
        cls._check_pipeline_config(config)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "ulysses_size, quant",
    [
        pytest.param(2, None, id="2"),
        pytest.param(4, None, id="4"),
        pytest.param(8, None, id="8"),
        pytest.param(2, QuantAttentionConfig(qk_dtype="fp8"), id="fp8"),
        pytest.param(2, VCQuantAttentionConfig(repair_budget=0.005), id="vc_repair"),
    ],
)
def test_sequence_parallel_sizes_that_divide_heads_and_text_windows_load(ulysses_size, quant):
    mapping = VisualGenMapping(world_size=ulysses_size, rank=0, ulysses_size=ulysses_size)
    for cls in (Flux3Pipeline, Flux3DistilledPipeline):
        cls._check_pipeline_config(
            config_stub(
                cls.flow_map,
                visual_gen_mapping=mapping,
                attention=SimpleNamespace(
                    backend="TRTLLM", sparse_attention_config=None, quant_attention_config=quant
                ),
                torch_compile=SimpleNamespace(enable=False),
            )
        )


@pytest.mark.cpu_only
def test_warmup_text_windows_are_checked_before_loading():
    def check(windows):
        config = config_stub(extra_attrs={"variant": None, "warmup_text_windows": windows})
        Flux3Pipeline._check_pipeline_config(config)

    for windows in (None, [], [240, 80], (8192,)):
        check(windows)
    for windows in ([100], [0], [8240], [True], ["160"], 240, "240"):
        with pytest.raises(ValueError, match="multiples of 80 tokens up to 8160, or 8192"):
            check(windows)


# Cache-DiT with CUDA graphs, which captures each block as its own graph.
BLOCK_GRAPHS = dict(
    cache=CacheDiTConfig(), cache_backend="cache_dit", cuda_graph=SimpleNamespace(enable=True)
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, blocks",
    [
        pytest.param(Flux3Pipeline, ["image_mode_blocks", "single_transformer_blocks"], id="base"),
        pytest.param(
            Flux3DistilledPipeline,
            ["image_mode_blocks", "txt_mode_blocks", "single_transformer_blocks"],
            id="klein",
        ),
    ],
)
def test_cache_dit_with_cuda_graphs_captures_the_blocks_forward_runs(cls, blocks):
    """Cache-DiT with CUDA graphs loads and graphs only the blocks forward runs."""
    config = config_stub(cls.flow_map, torch_compile=SimpleNamespace(enable=False), **BLOCK_GRAPHS)
    cls._check_pipeline_config(config)
    pipeline = bare_pipeline(cls, config)
    assert pipeline._uses_blockwise_cuda_graphs()
    pipeline.transformer = torch.nn.Module()
    for stack in ("image_mode_blocks", "image_cond_mode_blocks", "txt_mode_blocks"):
        setattr(pipeline.transformer, stack, torch.nn.ModuleList([torch.nn.Identity()] * 2))
    pipeline.transformer.single_transformer_blocks = torch.nn.ModuleList([torch.nn.Identity()] * 2)
    pipeline.offloader = SimpleNamespace(stages=list)
    pipeline._setup_blockwise_cuda_graphs()
    assert list(pipeline._cuda_graph_runners) == [
        f"transformer.{stack}.{index}" for stack in blocks for index in range(2)
    ]


class RecordingCacheAccelerator:
    """Logs each refresh with the number of transformer calls made before it."""

    def __init__(self, calls: list):
        self.calls, self.refreshes = calls, []

    def is_enabled(self) -> bool:
        return True

    def refresh(self, num_inference_steps: int, separate_cfg=None) -> None:
        self.refreshes.append((num_inference_steps, len(self.calls)))

    def get_stats(self) -> dict:
        return {}


@pytest.mark.cpu_only
@pytest.mark.parametrize("cls", PIPELINES)
def test_each_request_refreshes_the_cache_before_its_first_step(cls):
    pipeline = cpu_pipeline(cls)
    pipeline.cache_accelerator = RecordingCacheAccelerator(pipeline.transformer.calls)
    for _ in range(2):
        pipeline.forward("a cat", height=64, width=64, num_inference_steps=3, seed=0)
    assert isinstance(pipeline.cache_accelerator, RecordingCacheAccelerator)
    assert pipeline.cache_accelerator.refreshes == [(3, 0), (3, 3)]


def load_pipeline_config(path: Path, **args) -> DiffusionPipelineConfig:
    return DiffusionPipelineConfig.from_pretrained(
        str(path), args=VisualGenArgs(model=str(path), **args), device="cpu"
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("flow_map", [True, False], ids=["klein", "base"])
def test_auto_pipeline_picks_the_class_from_the_checkpoint(tmp_path, flow_map):
    config = tiny_config(flow_map)
    write_checkpoint(tmp_path, config, diffusers_weights(config))
    with MetaInitMode():
        pipeline = AutoPipeline.from_config(load_pipeline_config(tmp_path), str(tmp_path))
    assert type(pipeline) is (Flux3DistilledPipeline if flow_map else Flux3Pipeline)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "checkpoint_flow_map, class_name, expected",
    [
        pytest.param(
            True, "Flux3ModularPipeline", "Flux3DistilledModularPipeline", id="base_name_klein"
        ),
        pytest.param(
            False, "Flux3DistilledModularPipeline", "Flux3ModularPipeline", id="klein_name_base"
        ),
    ],
)
def test_registered_manifest_names_must_agree_with_flow_map(
    tmp_path, checkpoint_flow_map, class_name, expected
):
    config = tiny_config(checkpoint_flow_map)
    write_checkpoint(tmp_path, config, diffusers_weights(config), class_name=class_name)
    with pytest.raises(ValueError, match=f"set the manifest _class_name to {expected}"):
        with MetaInitMode():
            AutoPipeline.from_config(load_pipeline_config(tmp_path), str(tmp_path))


@pytest.mark.cpu_only
@pytest.mark.parametrize("flow_map", [True, False], ids=["klein", "base"])
def test_sol_and_skip_softmax_pass_the_check_and_vsa_is_rejected(tmp_path, flow_map):
    config = tiny_config(flow_map)
    write_checkpoint(tmp_path, config, diffusers_weights(config))
    cls = Flux3DistilledPipeline if flow_map else Flux3Pipeline

    def attention(sparse) -> DiffusionPipelineConfig:
        attention_config = AttentionConfig(backend="TRTLLM", sparse_attention_config=sparse)
        return load_pipeline_config(tmp_path, attention_config=attention_config)

    cls._check_pipeline_config(attention(SolAttentionConfig(**SOL_SETTINGS)))
    cls._check_pipeline_config(attention(SkipSoftmaxAttentionConfig(threshold_scale_factor=0.0)))
    with pytest.raises(ValueError, match="Video Sparse Attention"):
        cls._check_pipeline_config(attention(VideoSparseAttentionConfig()))


@pytest.mark.cpu_only
@pytest.mark.parametrize("flow_map", [True, False], ids=["klein", "base"])
def test_quantized_attention_passes_the_check_unless_trtllm_is_compiled_and_graphed(
    tmp_path, flow_map
):
    config = tiny_config(flow_map)
    write_checkpoint(tmp_path, config, diffusers_weights(config))
    cls = Flux3DistilledPipeline if flow_map else Flux3Pipeline

    def load(
        backend: str,
        quant: QuantAttentionConfig | VCQuantAttentionConfig,
        compile: bool,
        graphs: bool,
    ) -> DiffusionPipelineConfig:
        # The attention config validates the recipe against the GPU, so patch it to SM100.
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            return load_pipeline_config(
                tmp_path,
                attention_config=AttentionConfig(backend=backend, quant_attention_config=quant),
                torch_compile_config=TorchCompileConfig(enable=compile),
                cuda_graph_config=CudaGraphConfig(enable=graphs),
            )

    fp8 = dict(qk_dtype="fp8", v_dtype="fp8")
    for quant in (VCQuantAttentionConfig(**VC_SETTINGS), QuantAttentionConfig(**fp8)):
        cls._check_pipeline_config(load("TRTLLM", quant, compile=True, graphs=False))
        cls._check_pipeline_config(load("TRTLLM", quant, compile=False, graphs=True))
        with pytest.raises(
            ValueError, match="torch_compile_config together with cuda_graph_config"
        ):
            cls._check_pipeline_config(load("TRTLLM", quant, compile=True, graphs=True))
    cls._check_pipeline_config(
        load("CUDNN", QuantAttentionConfig(**fp8), compile=True, graphs=True)
    )


# =============================================================================
# Request contract
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_images", [0, 2, 4])
def test_num_images_per_prompt_is_a_client_error_raised_first(num_images):
    pipeline = bare_pipeline()
    pipeline.forward = MagicMock(side_effect=AssertionError("must not generate"))
    req = make_request(png_bytes(64, 64), num_images_per_prompt=num_images)
    with pytest.raises(ValueError, match="num_images_per_prompt") as error:
        pipeline.prepare_request(req)
    assert req.prepared_inputs == {} and req.params.height is None
    with pytest.raises(ValueError, match="num_images_per_prompt"):
        pipeline.infer(req)
    assert pipeline.classify_request_failure(error.value) == "client"
    assert pipeline.classify_request_failure(RuntimeError("internal")) is None


@pytest.mark.cpu_only
def test_infer_takes_one_prompt_per_request():
    pipeline = bare_pipeline()
    pipeline.forward = MagicMock(side_effect=AssertionError("must not generate"))
    req = make_request()
    req.prompt = ["a", "b"]
    with pytest.raises(ValueError, match="one prompt per request, got 2") as error:
        pipeline.infer(req)
    assert pipeline.classify_request_failure(error.value) == "client"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "references, message",
    [
        pytest.param([b"not an image"], "Unable to decode", id="undecodable"),
        pytest.param(
            [png_bytes(32, 32, seed) for seed in range(MAX_REFERENCES + 1)],
            "at most 10 reference images",
            id="too_many",
        ),
        pytest.param([png_bytes(32, 32), png_bytes(10, 40)], "at least 16 pixels", id="tiny"),
    ],
)
def test_bad_references_are_client_errors_raised_while_preparing(references, message):
    pipeline = bare_pipeline()
    req = make_request(*references)
    with pytest.raises(ValueError, match=message) as error:
        pipeline.prepare_request(req)
    assert req.prepared_inputs == {}
    assert pipeline.classify_request_failure(error.value) == "client"


@pytest.mark.cpu_only
def test_prepare_request_resolves_size_and_infer_reuses_references():
    pipeline = bare_pipeline()
    req = make_request(png_bytes(56, 40))
    pipeline.prepare_request(req)

    references = req.prepared_inputs["references"]
    # A single reference is padded to its 64 x 64 canvas, which sets the output size.
    assert (req.params.height, req.params.width) == (64, 64)
    assert references.shapes == ((64, 64),)
    assert references.crop == (4, 12, 60, 52)
    assert pipeline.request_warmup_cache_key(req) == (64, 64, 1, ((64, 64),))

    pipeline.forward = MagicMock(return_value="output")
    assert pipeline.infer(req) == "output"
    assert pipeline.forward.call_args.args == ("edit this image",)
    assert pipeline.forward.call_args.kwargs["image"] is references
    assert pipeline.forward.call_args.kwargs["height"] == 64


@pytest.mark.cpu_only
def test_default_params_edit_keeps_the_reference_size():
    pipeline = bare_pipeline()
    with patch.object(VisualGen, "__init__", lambda self, *args, **kwargs: None):
        vg = VisualGen.__new__(VisualGen)
    vg.executor = MagicMock(
        default_generation_params=pipeline.default_generation_params, extra_param_specs={}
    )
    params = vg.default_params
    params.image_reference = [MediaRef(content=png_bytes(56, 40), format="bytes")]
    req = SimpleNamespace(params=params, prepared_inputs={})
    pipeline.prepare_request(req)
    # default_params fills in 1024 without marking it as set, so the edit keeps the reference's size.
    assert (params.height, params.width) == (64, 64)
    assert req.prepared_inputs["references"].crop == (4, 12, 60, 52)


@pytest.mark.cpu_only
def test_explicit_size_drops_the_crop_back():
    pipeline = bare_pipeline()
    req = make_request(png_bytes(56, 40), height=128)
    pipeline.prepare_request(req)
    assert (req.params.height, req.params.width) == (128, 64)
    assert req.prepared_inputs["references"].crop is None


@pytest.mark.cpu_only
def test_warmup_keys_keep_reference_count_and_order():
    pipeline = bare_pipeline()
    text_only = make_request(height=1024, width=1024)
    pipeline.prepare_request(text_only)
    assert pipeline.request_warmup_cache_key(text_only) == (1024, 1024)

    two = make_request(png_bytes(2000, 1500), png_bytes(300, 200), height=512, width=512)
    pipeline.prepare_request(two)
    assert pipeline.request_warmup_cache_key(two) == (512, 512, 2, ((880, 1168), (192, 288)))


@pytest.mark.cpu_only
def test_output_size_defaults():
    pipeline = bare_pipeline()
    assert pipeline._prepare_references(None, None, None) == (None, 1024, 1024)
    assert pipeline._prepare_references(None, 512, None) == (None, 512, 1024)
    # Prepared references keep the crop box they were resolved with.
    prepared = Flux3References((torch.zeros(1, 3, 64, 80),), crop=(1, 2, 3, 4))
    assert pipeline._prepare_references(prepared, 64, 80) == (prepared, 64, 80)


# =============================================================================
# Reference preprocessing (Diffusers Flux3ImageProcessor / BFL rule)
# =============================================================================


def to_pil(width: int, height: int, seed: int = 0) -> PIL.Image.Image:
    return load_reference_images(png_bytes(width, height, seed))[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "size, shape, crop",
    [
        # 12 MP photo: fitted to 2341 x 1756 so its 16-px canvas stays within 4 MP.
        pytest.param((4032, 3024), (1760, 2352), (5, 2, 2346, 1758), id="photo_12mp"),
        # Rounding up to the grid overshoots 4 MP, so the scale backs off once.
        pytest.param((2047, 2049), (2048, 2048), (5, 4, 2042, 2043), id="backoff"),
        pytest.param((2048, 2048), (2048, 2048), None, id="exactly_4mp"),
        pytest.param((8000, 100), (64, 4096), (0, 6, 4096, 57), id="side_cap_and_min_side"),
        pytest.param((69, 51), (64, 80), (5, 6, 74, 57), id="small"),
    ],
)
def test_single_reference_is_fitted_and_padded_to_its_canvas(size, shape, crop):
    references = preprocess_references([to_pil(*size)])
    (image,) = references.images
    assert image.shape == (1, 3, *shape)
    assert image.dtype == torch.float32 and image.is_contiguous()
    assert shape[0] % 16 == 0 and shape[1] % 16 == 0
    assert shape[0] * shape[1] <= 4 * 1024 * 1024
    assert references.crop == crop
    if crop is not None:
        left, top, right, bottom = crop
        fitted_aspect = (right - left) / (bottom - top)
        assert fitted_aspect / (size[0] / size[1]) == pytest.approx(1.0, abs=0.01)


@pytest.mark.cpu_only
def test_small_reference_keeps_its_pixels_and_reflects_into_the_padding():
    source = to_pil(69, 51)
    references = preprocess_references([source])
    (image,) = references.images
    left, top, right, bottom = references.crop
    expected = 2.0 * torch.from_numpy(np.asarray(source, np.float32) / 255.0).permute(2, 0, 1) - 1
    torch.testing.assert_close(image[0, :, top:bottom, left:right], expected, rtol=0, atol=0)
    # Reflection mirrors around the edge pixel without repeating it.
    torch.testing.assert_close(image[0, :, top, left - 1], image[0, :, top, left + 1])


@pytest.mark.cpu_only
def test_reference_smaller_than_a_token_is_mirrored():
    references = preprocess_references([to_pil(10, 10)])
    (image,) = references.images
    assert image.shape == (1, 3, 64, 64) and references.crop == (27, 27, 37, 37)
    # Symmetric padding repeats the edge pixel.
    torch.testing.assert_close(image[0, :, 27, 26], image[0, :, 27, 27])


@pytest.mark.cpu_only
def test_multiple_references_are_fitted_under_1mp_and_center_cropped():
    references = preprocess_references([to_pil(2000, 1500), to_pil(300, 200), to_pil(1024, 1024)])
    assert references.shapes == ((880, 1168), (192, 288), (1024, 1024))
    assert references.crop is None
    assert references.num_tokens == 55 * 73 + 12 * 18 + 64 * 64


@pytest.mark.cpu_only
def test_reference_decoding_applies_exif_orientation_and_drops_alpha():
    buffer = io.BytesIO()
    exif = PIL.Image.Exif()
    exif[0x0112] = 6  # Rotated 90 degrees.
    PIL.Image.new("RGB", (40, 20), (200, 10, 10)).save(buffer, format="JPEG", exif=exif)
    rgba = PIL.Image.new("RGBA", (8, 8), (10, 20, 30, 0))
    rotated, opaque = load_reference_images([buffer.getvalue(), rgba])
    assert rotated.size == (20, 40) and rotated.mode == "RGB"
    assert opaque.mode == "RGB" and opaque.getpixel((0, 0)) == (10, 20, 30)
    with pytest.raises(ValueError, match="PIL images or encoded bytes"):
        load_reference_images(["/path/to/image.png"])


@pytest.mark.cpu_only
def test_reference_decoding_rejects_16_bit_grayscale():
    buffer = io.BytesIO()
    PIL.Image.fromarray(np.full((8, 8), 40000, dtype=np.uint16)).save(buffer, format="PNG")
    assert PIL.Image.open(io.BytesIO(buffer.getvalue())).mode == "I;16"
    with pytest.raises(ValueError, match="rescale it to 8 bits"):
        load_reference_images(buffer.getvalue())


# =============================================================================
# Scheduler and text encoder
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_steps, second_sigma, last_sigma",
    [(50, 0.99706376, 0.12390487), (16, 0.99047166, 0.31600547)],
)
def test_scheduler_matches_diffusers_flux3_recipe(num_steps, second_sigma, last_sigma):
    scheduler = flux3_scheduler()
    assert isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
    assert scheduler.config["shift"] == SCHEDULER_SHIFT == 6.93
    timesteps = set_flux3_timesteps(scheduler, num_steps, torch.device("cpu"))
    linear = np.linspace(1.0, 1.0 / num_steps, num_steps).astype(np.float32)
    shifted = SCHEDULER_SHIFT * linear / (1 + (SCHEDULER_SHIFT - 1) * linear)
    sigmas = scheduler.sigmas
    assert len(timesteps) == num_steps and len(sigmas) == num_steps + 1
    torch.testing.assert_close(sigmas[:-1], torch.from_numpy(shifted), rtol=1e-6, atol=0)
    assert sigmas[0].item() == pytest.approx(1.0, abs=1e-6) and sigmas[-1].item() == 0.0
    assert sigmas[1].item() == pytest.approx(second_sigma, abs=1e-6)
    assert sigmas[-2].item() == pytest.approx(last_sigma, abs=1e-6)
    torch.testing.assert_close(timesteps, sigmas[:-1] * 1000)
    assert scheduler.begin_index == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_tokens, padded",
    [(1, 80), (8, 80), (80, 80), (81, 160), (8161, 8192), (8192, 8192)],
)
def test_text_window_rounds_up_to_80_tokens_capped_at_8192(num_tokens, padded):
    assert padded_text_length(num_tokens) == padded


class FakeTokenizer:
    def __init__(self, num_tokens: int):
        self.num_tokens, self.calls = num_tokens, []

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        length = min(self.num_tokens, kwargs["max_length"])
        if kwargs.get("padding") == "max_length":
            length = kwargs["max_length"]
        mask = torch.zeros(1, length, dtype=torch.long)
        mask[:, : min(self.num_tokens, length)] = 1
        return {"input_ids": torch.ones(1, length, dtype=torch.long), "attention_mask": mask}


class FakeProcessor:
    def __init__(self, num_tokens: int):
        self.tokenizer, self.templates = FakeTokenizer(num_tokens), []

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        return "<templated>"


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_tokens", [8, 81, 9000])
def test_tokenize_uses_the_chat_template_and_right_pads_to_the_window(num_tokens):
    pipeline = bare_pipeline()
    pipeline.processor = processor = FakeProcessor(num_tokens)
    input_ids, attention_mask = pipeline._tokenize("a cat")
    window = padded_text_length(min(num_tokens, TEXT_MAX_TOKENS))
    assert input_ids.shape == attention_mask.shape == (1, window)
    assert processor.templates == [
        ([{"role": "user", "content": "a cat"}], {"tokenize": False, "add_generation_prompt": True})
    ]
    measure, pad = processor.tokenizer.calls
    assert measure["truncation"] and measure["max_length"] == TEXT_MAX_TOKENS
    assert pad["padding"] == "max_length" and pad["padding_side"] == "right"
    assert pad["max_length"] == window


def tiny_qwen3_vl(num_layers: int = 6):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 3, 3],
                "mrope_interleaved": True,
            },
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=64,
            deepstack_visual_indexes=[0],
            num_position_embeddings=16,
        ),
    )
    return Qwen3VLForConditionalGeneration(config).eval()


@pytest.mark.cpu_only
def test_text_encoder_trim_keeps_selected_hidden_states_and_drops_vision(monkeypatch):
    model = tiny_qwen3_vl()
    full = copy.deepcopy(model)
    layers = (2, 4)
    trim_for_text(model, max(layers))

    assert model.model.visual is None
    assert not any("visual" in name for name, _ in model.named_parameters())
    assert len(model.model.language_model.layers) == 4
    assert isinstance(model.model.language_model.norm, torch.nn.Identity)

    monkeypatch.setattr(pipeline_flux3, "HIDDEN_STATE_LAYERS", layers)
    pipeline = bare_pipeline()
    pipeline.text_encoder = model
    input_ids = torch.randint(0, 100, (1, 12), generator=torch.Generator().manual_seed(1))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:, 9:] = 0
    actual = pipeline._encode_prompt(input_ids, attention_mask)

    # The reference runs the untrimmed model the way Diffusers calls it.
    position_ids = torch.arange(12)[None].masked_fill(attention_mask == 0, 1)
    with torch.no_grad():
        hidden_states = full(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
    expected = torch.cat([hidden_states[k] for k in layers], dim=-1)
    assert actual.shape == (1, 12, 2 * 64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    model.to(torch.bfloat16)
    assert pipeline._encode_prompt(input_ids, attention_mask).dtype == torch.bfloat16


@pytest.mark.cpu_only
def test_text_encoder_trim_limits():
    model = tiny_qwen3_vl()
    trim_for_text(model, 6)
    # Keeping every layer keeps the final norm, which the last hidden state includes.
    assert not isinstance(model.model.language_model.norm, torch.nn.Identity)
    for last_layer in (0, 7):
        with pytest.raises(ValueError, match="not in 1..6"):
            trim_for_text(tiny_qwen3_vl(), last_layer)


@pytest.mark.cpu_only
def test_text_encoder_loads_in_the_pipeline_dtype_trimmed_and_without_vision(tmp_path, monkeypatch):
    num_layers = max(HIDDEN_STATE_LAYERS)
    text_encoder_dir = str(tmp_path / "text_encoder")
    tiny_qwen3_vl(num_layers + 1).save_pretrained(text_encoder_dir)
    processors = []
    monkeypatch.setattr(
        pipeline_flux3.AutoProcessor,
        "from_pretrained",
        lambda path: processors.append(path) or "processor",
    )
    pipeline = bare_pipeline()
    skip = [PipelineComponent.VAE, PipelineComponent.SCHEDULER]
    pipeline.load_standard_components(str(tmp_path), torch.device("cpu"), skip)
    model = pipeline.text_encoder
    assert processors == [text_encoder_dir] and pipeline.processor == "processor"
    assert model.model.visual is None and not model.training
    assert len(model.model.language_model.layers) == num_layers
    assert isinstance(model.model.language_model.norm, torch.nn.Identity)
    assert {parameter.dtype for parameter in model.parameters()} == {torch.bfloat16}


# =============================================================================
# Generation on CPU with a fake transformer
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "guidance_scale, negative_prompt, prompts",
    [
        pytest.param(1.0, None, ["a cat"], id="cfg1"),
        pytest.param(1.0, "blurry", ["a cat"], id="cfg1_ignores_negative"),
        pytest.param(3.5, None, ["a cat", ""], id="cfg3.5"),
        pytest.param(0.5, "blurry", ["a cat", "blurry"], id="cfg0.5"),
    ],
)
def test_base_runs_the_unconditional_sample_only_with_guidance(
    guidance_scale, negative_prompt, prompts
):
    pipeline = cpu_pipeline(Flux3Pipeline)
    output = pipeline.forward(
        "a cat",
        negative_prompt=negative_prompt,
        height=64,
        width=48,
        num_inference_steps=2,
        guidance_scale=guidance_scale,
        seed=0,
    )
    assert output.image.shape == (1, 64, 48, 3) and output.image.dtype == torch.uint8
    assert pipeline.text_encoder.tokenized == prompts
    assert len(pipeline.text_encoder.encoded) == len(prompts)
    calls = pipeline.transformer.calls
    assert len(calls) == 2
    for call in calls:
        assert dict(call["layout"])["text"] == (80,) * len(prompts)
        assert "target_timestep" not in call
        assert "x_text" not in call and "_flux3_text_cos" not in call


@pytest.mark.cpu_only
def test_guidance_combines_conditional_first_as_diffusers_does():
    pipeline = bare_pipeline()
    # Packed samples are (conditional, unconditional).
    prediction = torch.tensor([[1.0], [2.0]])
    torch.testing.assert_close(
        pipeline._guide(prediction, 2, 3.5, cfg_parallel=False), torch.tensor([[-1.5]])
    )
    torch.testing.assert_close(pipeline._guide(prediction[:1], 1, 1.0, False), prediction[:1])


@pytest.mark.cpu_only
@pytest.mark.parametrize("conditional", [True, False], ids=["cfg_rank0", "cfg_rank1"])
def test_cfg_parallel_ranks_split_the_samples_and_gather_conditional_first(
    monkeypatch, conditional
):
    mapping = SimpleNamespace(
        cfg_size=2, seq_size=1, is_cfg_conditional=conditional, cfg_group="cfg_group"
    )
    pipeline = cpu_pipeline(Flux3Pipeline, config_stub(visual_gen_mapping=mapping))
    gathered = []

    def all_gather(outputs, tensor, group=None):
        # CFG rank 0 holds the conditional prediction (3), rank 1 the unconditional (1).
        assert group == "cfg_group" and len(outputs) == 2
        gathered.append(tensor.clone())
        outputs[0].fill_(3.0)
        outputs[1].fill_(1.0)

    monkeypatch.setattr(pipeline_flux3.dist, "all_gather", all_gather)
    kwargs = dict(height=64, width=64, num_inference_steps=2, seed=0)
    # Both ranks encode both prompts and keep their own: the long prompt pads to 160 tokens.
    long_prompt = " ".join(["cat"] * 80)
    pipeline.forward(long_prompt, negative_prompt="blurry", guidance_scale=3.5, **kwargs)
    assert pipeline.text_encoder.tokenized == [long_prompt, "blurry"]
    assert len(pipeline.text_encoder.encoded) == 2
    text = (160,) if conditional else (80,)
    assert all(dict(call["layout"])["text"] == text for call in pipeline.transformer.calls)
    # Each rank sends its own single-sample prediction, once per step.
    assert len(gathered) == 2 and all(torch.all(tensor == 1) for tensor in gathered)
    combined = pipeline._guide(torch.zeros(4, 2), 1, 3.5, cfg_parallel=True)
    torch.testing.assert_close(combined, torch.full((4, 2), 1.0 + 3.5 * (3.0 - 1.0)))

    # Without guidance both CFG ranks run the prompt and exchange nothing.
    gathered.clear()
    pipeline.text_encoder.tokenized.clear()
    pipeline.forward("a cat", negative_prompt="blurry", guidance_scale=1.0, **kwargs)
    assert pipeline.text_encoder.tokenized == ["a cat"] and gathered == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("guidance_scale", [None, 1.0])
def test_klein_samples_one_context_and_targets_the_next_timestep(guidance_scale):
    pipeline = cpu_pipeline(Flux3DistilledPipeline)
    kwargs = dict(height=64, width=64, num_inference_steps=3, guidance_scale=guidance_scale)
    pipeline.forward("a cat", seed=0, **kwargs)
    assert pipeline.text_encoder.tokenized == ["a cat"]
    calls = pipeline.transformer.calls
    assert dict(calls[0]["layout"])["text"] == (80,)
    timesteps = torch.stack([call["timestep"] for call in calls])
    targets = torch.stack([call["target_timestep"] for call in calls])[:, 0]
    torch.testing.assert_close(targets[:-1], timesteps[1:])
    assert targets[-1].item() == 0.0
    assert {"x_text", "_flux3_text_cos"} <= calls[0].keys()
    assert calls[0]["x_text"].dtype == torch.bfloat16
    assert not any(key.endswith(("_ids", "_timesteps")) for key in calls[0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("cls", PIPELINES)
def test_transformer_gets_the_normalized_step_time(cls):
    """Every call carries the scheduler timestep / 1000 as the image flow time, as SOL reads it."""
    pipeline = cpu_pipeline(cls)
    pipeline.forward("a cat", height=64, width=64, num_inference_steps=4, seed=0)
    calls = pipeline.transformer.calls
    for call in calls:
        assert call["timestep"].shape == () and call["timestep"].dtype == torch.float32
    times = torch.stack([call["timestep"] for call in calls])
    expected = set_flux3_timesteps(flux3_scheduler(), 4, torch.device("cpu")) / 1000
    torch.testing.assert_close(times, expected, rtol=0, atol=0)
    # Klein Base's step-independent streams attend at the first step's time.
    static = pipeline.transformer.static_timesteps
    assert len(static) == 1 and static[0].item() == 1.0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, prompt, kwargs, message",
    [
        pytest.param(
            Flux3DistilledPipeline,
            "a cat",
            dict(guidance_scale=2.0),
            "omit guidance_scale",
            id="klein_guidance",
        ),
        pytest.param(
            Flux3DistilledPipeline,
            "a cat",
            dict(negative_prompt="blurry"),
            "no negative prompt",
            id="klein_negative",
        ),
        pytest.param(Flux3Pipeline, ["a cat"], {}, "one prompt string", id="prompt_list"),
        pytest.param(
            Flux3Pipeline, "a cat", dict(num_inference_steps=0), "must be positive", id="steps0"
        ),
        pytest.param(Flux3Pipeline, "a cat", dict(height=72), "multiples of", id="size"),
        pytest.param(
            Flux3Pipeline, "a cat", dict(image=[]), "at least one reference", id="no_references"
        ),
    ],
)
def test_request_content_errors_are_client_errors_raised_before_encoding(
    cls, prompt, kwargs, message
):
    pipeline = cpu_pipeline(cls)
    kwargs = {"height": 64, "width": 64, **kwargs}
    with pytest.raises(ValueError, match=message) as error:
        pipeline.forward(prompt, seed=0, **kwargs)
    assert pipeline.classify_request_failure(error.value) == "client"
    assert pipeline.text_encoder.tokenized == []


@pytest.mark.cpu_only
def test_edit_is_generated_on_the_reference_canvas_and_cropped_back():
    pipeline = cpu_pipeline(Flux3DistilledPipeline)
    output = pipeline.forward("a cat", num_inference_steps=1, seed=0, image=png_bytes(56, 40))
    assert output.image.shape == (1, 40, 56, 3)
    call = pipeline.transformer.calls[0]
    assert dict(call["layout"])["image_cond"] == (16,)
    assert call["x_image_cond"].dtype == torch.bfloat16


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, texts",
    [
        # Klein Base pairs each prompt window with the 80-token default negative prompt.
        pytest.param(Flux3Pipeline, [(80, 80), (160, 80)], id="base"),
        pytest.param(Flux3DistilledPipeline, [(80,), (160,)], id="klein"),
    ],
)
def test_run_warmup_covers_two_text_windows_for_text_to_image_and_a_matching_edit(cls, texts):
    assert WARMUP_TEXT_WINDOWS == (80, 160)

    def run_warmup():
        pipeline = cpu_pipeline(cls)
        pipeline._run_warmup(64, 80, 1, 2)
        return pipeline

    pipeline = run_warmup()
    num_samples = len(texts[0])
    covered = [
        (dict(call["layout"])["image_cond"], dict(call["layout"])["text"])
        for call in pipeline.transformer.calls
    ]
    expected = []
    for image_cond in (0, 20):
        for text in texts:
            expected += [((image_cond,) * num_samples, text)] * 2
    assert covered == expected
    assert pipeline._warmup_reference_keys == {(64, 80, 1, ((64, 80),))}

    # Warmup is deterministic: a second run feeds the transformer the same latents.
    repeat = run_warmup()
    for call, repeated in zip(pipeline.transformer.calls, repeat.transformer.calls):
        torch.testing.assert_close(repeated["x_image"], call["x_image"], rtol=0, atol=0)


@pytest.mark.cpu_only
def test_run_warmup_skips_the_edit_when_ulysses_cannot_split_its_reference():
    # A 2048 x 2432 warmup refits its gray reference to 16263 tokens, which 2 ranks cannot split.
    mapping = SimpleNamespace(seq_size=2, cfg_size=1)
    pipeline = cpu_pipeline(Flux3Pipeline, config_stub(visual_gen_mapping=mapping))
    pipeline.forward = MagicMock()
    pipeline._run_warmup(2048, 2432, 1, 1)
    assert pipeline.forward.call_count == len(WARMUP_TEXT_WINDOWS)
    assert all(call.kwargs["image"] is None for call in pipeline.forward.call_args_list)
    assert pipeline._warmup_reference_keys == set()


def warm_up(pipeline: Flux3Pipeline) -> None:
    """Flux3Pipeline.warmup with the base warmup reduced to one 64 x 80, two-step pass."""

    def base_warmup(self):
        self._warmed_up_shapes = {self.warmup_cache_key(64, 80)}
        self._run_warmup(64, 80, 1, 2)

    with patch.object(BasePipeline, "warmup", base_warmup):
        pipeline.warmup()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, texts",
    [
        pytest.param(Flux3Pipeline, [(80, 80), (160, 80), (240, 80), (320, 80)], id="base"),
        pytest.param(Flux3DistilledPipeline, [(80,), (160,), (240,), (320,)], id="klein"),
    ],
)
def test_warmup_covers_configured_windows_for_text_to_image_only(cls, texts):
    """Configured windows warm text-to-image but not edits, and enter the block graph keys."""
    extra_attrs = {"variant": None, "warmup_text_windows": (320, 240)}
    pipeline = cpu_pipeline(cls, config_stub(cls.flow_map, extra_attrs=extra_attrs, **BLOCK_GRAPHS))
    warm_up(pipeline)
    num_samples = len(texts[0])
    covered = [
        (dict(call["layout"])["image_cond"], dict(call["layout"])["text"])
        for call in pipeline.transformer.calls
    ]
    expected = [((0,) * num_samples, text) for text in texts for _ in range(2)]
    expected += [((20,) * num_samples, text) for text in texts[:2] for _ in range(2)]
    assert covered == expected
    edit = (64, 80, 1, ((64, 80),))
    assert pipeline._warmed_up_shapes == {(64, 80, text) for text in texts} | {edit}


@pytest.mark.cpu_only
@pytest.mark.parametrize("window", [80, 160, 640, 8192])
def test_warmup_prompt_is_the_shortest_prompt_of_each_window(window):
    pipeline = cpu_pipeline(Flux3DistilledPipeline)

    def text_window(words):
        return pipeline._tokenize(" ".join(words))[0].shape[1]

    words = pipeline._warmup_prompt(window).split()
    assert set(words) == {"warmup"}
    assert text_window(words) == window
    assert len(words) == 1 or text_window(words[1:]) < window
    # Doubling, then bisecting: at most 32 tokenizer calls even for 8192 tokens.
    assert len(pipeline.text_encoder.tokenized) <= 32


@pytest.mark.cpu_only
def test_cuda_graphs_captured_after_warmup_are_capped(monkeypatch):
    """Warmed layouts never count toward the cap; graphs past it run eagerly and warn."""
    monkeypatch.setattr(pipeline_flux3, "MAX_LAZY_CUDA_GRAPHS", 2)
    warnings = []
    monkeypatch.setattr(
        pipeline_flux3.logger, "warning_once", lambda *message, key: warnings.append(key)
    )

    def setup_cuda_graphs(self):
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        # Keyed as Flux3Transformer2DModel.register_cuda_graph_extra_key_fns keys its graphs.
        runner.register_extra_key_fn("flux3_layout", lambda *args, **kwargs: kwargs.get("layout"))
        self._cuda_graph_runners["transformer"] = runner

    monkeypatch.setattr(BasePipeline, "_setup_cuda_graphs", setup_cuda_graphs)

    def graphed_pipeline():
        pipeline = bare_pipeline(Flux3DistilledPipeline)
        pipeline._setup_cuda_graphs()
        runner = pipeline._cuda_graph_runners["transformer"]

        def capture(key, fn, args, kwargs):
            runner.graphs[key] = MagicMock()
            runner.graph_outputs[key] = kwargs["layout"]

        monkeypatch.setattr(runner, "capture", capture)
        monkeypatch.setattr(runner, "replay", lambda key, args, kwargs: runner.graph_outputs[key])
        eager = []
        return (
            pipeline,
            runner,
            runner.wrap(lambda *, layout, phase=None: eager.append(layout)),
            eager,
        )

    def layout(window):
        return (("image", (20,)), ("image_cond", (0,)), ("text", (window,)))

    pipeline, runner, forward, eager = graphed_pipeline()
    pipeline._is_warmup = True
    for window in (80, 160):
        forward(layout=layout(window))
    pipeline._is_warmup = False
    for window in (80, 240, 320):
        forward(layout=layout(window))
    assert warnings == []
    for window in (400, 80, 160, 240, 320):
        forward(layout=layout(window))
    assert [dict(key) for key in runner.graphs] == [
        {"flux3_layout": layout(80)},
        {"flux3_layout": layout(160)},
        {"flux3_layout": layout(240), "flux3_after_warmup": True},
        {"flux3_layout": layout(320), "flux3_after_warmup": True},
    ]
    assert eager == [layout(400)]
    assert set(warnings) == {"flux3 lazy cuda graph cap"}

    # Without warmup, every graph counts.
    pipeline, runner, forward, eager = graphed_pipeline()
    pipeline._is_warmup = False
    for window in (80, 160, 240):
        forward(layout=layout(window))
    assert [dict(key).get("flux3_after_warmup") for key in runner.graphs] == [True, True]
    assert eager == [layout(240)]

    # A layout whose first attention phase took the last graph warns when its next one is refused.
    warnings.clear()
    pipeline, runner, forward, eager = graphed_pipeline()
    runner.register_extra_key_fn("phase", lambda *args, **kwargs: kwargs.get("phase"))
    pipeline._is_warmup = False
    forward(layout=layout(80), phase=0)
    forward(layout=layout(160), phase=0)
    assert warnings == []
    forward(layout=layout(160), phase=1)
    assert eager == [layout(160)]
    assert warnings == ["flux3 lazy cuda graph cap"]


@pytest.mark.cpu_only
def test_graph_runners_do_not_keep_the_pipeline_alive(monkeypatch):
    """The cap's key function holds its pipeline weakly, so a dropped pipeline is freed."""

    def setup_cuda_graphs(self):
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        self._cuda_graph_runners["transformer"] = runner

    monkeypatch.setattr(BasePipeline, "_setup_cuda_graphs", setup_cuda_graphs)
    pipeline = bare_pipeline(Flux3DistilledPipeline)
    pipeline._setup_cuda_graphs()
    runner = pipeline._cuda_graph_runners["transformer"]
    pipeline_ref = weakref.ref(pipeline)
    del pipeline
    gc.collect()
    assert pipeline_ref() is None
    key_fn = runner._extra_key_fns[pipeline_flux3._LAZY_GRAPH_KEY]
    assert key_fn(layout=(("text", (80,)),)) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, windows",
    [
        pytest.param(Flux3Pipeline, [(80, 80), (160, 80)], id="base"),
        pytest.param(Flux3DistilledPipeline, [(80,), (160,)], id="klein"),
    ],
)
def test_block_graph_warmup_keys_add_the_text_windows(cls, windows):
    pipeline = cpu_pipeline(cls, config_stub(cls.flow_map, **BLOCK_GRAPHS))

    def key(*references, prompt="a red fox", **params):
        req = make_request(*references, height=64, width=80)
        req.prompt = [prompt]
        vars(req.params).update(params)
        pipeline.prepare_request(req)
        return pipeline.request_warmup_cache_key(req)

    # Without warmed keys the executor compares nothing, so the prompt is not tokenized.
    assert key() == (64, 80)
    assert pipeline.text_encoder.tokenized == []

    warm_up(pipeline)
    edit = (64, 80, 1, ((64, 80),))
    assert pipeline._warmed_up_shapes == {(64, 80, window) for window in windows} | {edit}
    assert pipeline._warmup_reference_keys == {edit}

    assert key() == (64, 80, windows[0])
    assert key(png_bytes(80, 64)) == edit
    # 200 words and 3 template tokens pad to 240 tokens.
    assert key(prompt=" ".join(["fox"] * 200)) == (64, 80, (240, *windows[0][1:]))
    if not cls.flow_map:
        assert key(negative_prompt=" ".join(["blurry"] * 100)) == (64, 80, (80, 160))
        assert key(guidance_scale=1.0) == (64, 80, (80,))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "seq_size, kwargs, message",
    [
        pytest.param(2, dict(height=1008, width=1008), "3969 target tokens", id="target_sp2"),
        pytest.param(4, dict(height=880, width=1184), "4070 target tokens", id="target_sp4"),
        pytest.param(
            2,
            dict(height=1024, width=1024, image=png_bytes(80, 80)),
            "25 reference tokens",
            id="reference_sp2",
        ),
    ],
)
def test_sequence_parallel_token_counts_are_checked_before_encoding(seq_size, kwargs, message):
    mapping = SimpleNamespace(seq_size=seq_size, cfg_size=1)
    pipeline = cpu_pipeline(Flux3Pipeline, config_stub(visual_gen_mapping=mapping))
    pipeline.vae.encode = MagicMock(side_effect=AssertionError("must not encode"))
    with pytest.raises(ValueError, match=message) as error:
        pipeline.forward("a cat", seed=0, **kwargs)
    assert f"across {seq_size} ranks" in str(error.value)
    assert pipeline.classify_request_failure(error.value) == "client"
    assert pipeline.text_encoder.tokenized == [] and pipeline.text_encoder.encoded == []


@pytest.mark.cpu_only
def test_sequence_parallel_accepts_even_targets_and_checks_total_reference_tokens():
    mapping = SimpleNamespace(seq_size=2, cfg_size=1)
    pipeline = cpu_pipeline(Flux3Pipeline, config_stub(visual_gen_mapping=mapping))
    for seq_size in (2, 4, 8):
        pipeline.pipeline_config.visual_gen_mapping = SimpleNamespace(seq_size=seq_size)
        pipeline.validate_resolution(1024, 1024, 1)
    pipeline.pipeline_config.visual_gen_mapping = mapping
    # Two 80 x 80 references have 25 tokens each: odd per reference, 50 in total.
    references = [png_bytes(80, 80), png_bytes(80, 80, seed=1)]
    pipeline.forward("a cat", height=64, width=64, num_inference_steps=1, seed=0, image=references)
    assert dict(pipeline.transformer.calls[0]["layout"])["image_cond"] == (50, 50)


SOL_ATTENTION_STUB = SimpleNamespace(
    backend="TRTLLM",
    sparse_attention_config=SimpleNamespace(algorithm="sol_attn"),
    quant_attention_config=None,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kwargs, message",
    [
        pytest.param(dict(height=128, width=128), "more than 64 target tokens", id="target"),
        pytest.param(
            dict(height=256, width=256, image=png_bytes(64, 64)),
            "more than 64 reference tokens",
            id="reference",
        ),
    ],
)
def test_sol_rejects_one_block_streams_before_encoding(kwargs, message):
    pipeline = cpu_pipeline(Flux3Pipeline, config_stub(attention=SOL_ATTENTION_STUB))
    pipeline.vae.encode = MagicMock(side_effect=AssertionError("must not encode"))
    with pytest.raises(ValueError, match=message) as error:
        pipeline.forward("a cat", seed=0, **kwargs)
    assert pipeline.classify_request_failure(error.value) == "client"
    assert pipeline.text_encoder.tokenized == []
    pipeline.validate_resolution(128, 144, 1)


# =============================================================================
# GPU: real tiny transformer and VAE through the pipeline
# =============================================================================


# A checkpoint with the head_dim 128 that SOL and VC-Attention serve.
HEAD_DIM_128 = {"attention_head_dim": 128, "axes_dims_rope": [32] * 4}


def record_transformer_calls(pipeline: Flux3Pipeline) -> list:
    calls, forward = [], pipeline.transformer.forward

    def recording_forward(**kwargs):
        calls.append(kwargs)
        return forward(**kwargs)

    pipeline.transformer.forward = recording_forward
    return calls


def transformer_input_names(flow_map: bool, edit: bool) -> set:
    """The keyword arguments the real transformer reads for one text-to-image or edit step."""
    modalities = ("image", "image_cond", "text") if edit else ("image", "text")
    expected = {"layout", "timestep", "_flux3_joint_cos", "_flux3_joint_sin"}
    if flow_map:
        expected.add("target_timestep")
        for name in modalities:
            expected |= {f"x_{name}", f"_flux3_{name}_cos", f"_flux3_{name}_sin"}
        return expected
    expected |= {"x_image", "_flux3_image_cos", "_flux3_image_sin"}
    for name in modalities[1:]:
        expected |= {
            f"_flux3_{name}_{field}"
            for field in ("tokens", "single_shift", "single_scale", "single_gate")
        }
    return expected


FLOW_MAP = [pytest.param(True, id="klein"), pytest.param(False, id="base")]


@requires_cuda
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_text_to_image_and_edits_run_end_to_end(tmp_path, monkeypatch, flow_map):
    write_gpu_checkpoint(tmp_path, flow_map)
    pipeline = load_gpu_pipeline(tmp_path, monkeypatch)
    assert isinstance(pipeline.vae, AutoencoderKLFlux2) and pipeline.vae.dtype == torch.float32
    calls = record_transformer_calls(pipeline)

    def generate(seed=0, **kwargs):
        calls.clear()
        image = pipeline.forward("a red fox", num_inference_steps=2, seed=seed, **kwargs).image
        # The transformer ignores extra kwargs, but CUDA graphs would still capture them.
        expected = transformer_input_names(flow_map, edit="image" in kwargs)
        assert len(calls) == 2 and all(set(call) == expected for call in calls)
        tensors = [value for call in calls for value in call.values() if torch.is_tensor(value)]
        assert all(value.is_cuda for value in tensors)
        return image

    image = generate(height=64, width=48)
    assert image.shape == (1, 64, 48, 3) and image.dtype == torch.uint8
    torch.testing.assert_close(generate(height=64, width=48), image, rtol=0, atol=0)
    assert not torch.equal(generate(height=64, width=48, seed=1), image)

    reference, second = png_bytes(56, 40), png_bytes(64, 64, seed=1)
    assert generate(image=reference).shape == (1, 40, 56, 3)
    assert generate(image=reference, height=64, width=64).shape == (1, 64, 64, 3)
    assert generate(image=[reference, second], height=64, width=48).shape == (1, 64, 48, 3)


@requires_cuda
@pytest.mark.parametrize(
    "flow_map, sol",
    [
        pytest.param(True, False, id="klein"),
        pytest.param(False, False, id="base"),
        pytest.param(False, True, id="base-sol", marks=requires_sm100),
    ],
)
def test_pipeline_loader_compiles_warms_up_and_generates(tmp_path, monkeypatch, flow_map, sol):
    # Two dual-stream layers, so every block list is long enough to be compiled per block.
    overrides = HEAD_DIM_128 if sol else {}
    weights = write_gpu_checkpoint(tmp_path, flow_map, num_layers=2, **overrides)
    loaded = []
    patch_text_encoder_load(monkeypatch, loaded)
    attention = AttentionConfig(backend="VANILLA")
    if sol:
        sparse = SolAttentionConfig(**SOL_SETTINGS)
        attention = AttentionConfig(backend="TRTLLM", sparse_attention_config=sparse)
    # SOL-Attn needs streams longer than one 64-token block.
    height, width = (144, 160) if sol else (64, 80)
    args = VisualGenArgs(
        model=str(tmp_path),
        attention_config=attention,
        torch_compile_config=TorchCompileConfig(enable=True, enable_autotune=False),
        compilation_config=CompilationConfig(resolutions=[(height, width)]),
    )
    pipeline = PipelineLoader(args).load()

    assert type(pipeline) is (Flux3DistilledPipeline if flow_map else Flux3Pipeline)
    text_encoder_dir = str(tmp_path / "text_encoder")
    assert loaded == [("model", text_encoder_dir, torch.bfloat16), ("processor", text_encoder_dir)]
    assert pipeline.text_encoder.device.type == "cuda"
    assert pipeline.vae.dtype == torch.float32
    transformer = pipeline.transformer
    torch.testing.assert_close(
        transformer.context_embedder.weight, weights["context_embedder.weight"].cuda()
    )
    names = pipeline._find_transformer_blocks(transformer)
    assert names == [
        "image_mode_blocks",
        "image_cond_mode_blocks",
        "txt_mode_blocks",
        "single_transformer_blocks",
    ]
    blocks = [block for name in names for block in getattr(transformer, name)]
    assert len(blocks) == 3 * 2 + 2
    assert all(isinstance(block, torch._dynamo.eval_frame.OptimizedModule) for block in blocks)
    if sol:
        attentions = [m for m in transformer.modules() if isinstance(m, Flux3Attention)]
        assert attentions and all(isinstance(m.attn, SOLTrtllmAttention) for m in attentions)
    size = (height, width)
    assert pipeline._warmed_up_shapes == {size, (*size, 1, (size,))}

    # A request whose reference matches the warmed edit reuses its key.
    req = make_request(png_bytes(width, height))
    pipeline.prepare_request(req)
    assert pipeline.request_warmup_cache_key(req) in pipeline._warmed_up_shapes
    output = pipeline.infer(req)
    assert output.image.shape == (1, height, width, 3)

    output = pipeline.forward(
        "a red fox", height=height, width=width, num_inference_steps=2, seed=0
    )
    assert output.image.shape == (1, height, width, 3) and output.image.dtype == torch.uint8


@requires_cuda
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_pipeline_loader_fuses_runtime_lora(tmp_path, monkeypatch, flow_map):
    checkpoint = tmp_path / "checkpoint"
    weights = write_gpu_checkpoint(checkpoint, flow_map)
    lora = write_lora(tmp_path / "lora", lora_adapter(weights), alpha=8.0, bfl=True)
    modules = []

    def generate(**args):
        pipeline = load_gpu_pipeline(checkpoint, monkeypatch, **args)
        modules.append([name for name, _ in pipeline.transformer.named_modules()])
        kwargs = dict(height=64, width=64, num_inference_steps=2, seed=0)
        return pipeline.forward("a red fox", **kwargs).image

    base = generate()
    fused = generate(runtime_lora_config=RuntimeLoRAConfig(path=str(lora)))
    assert not torch.equal(fused, base)
    # Enabling LoRA leaves the fused QKV and gate/up topology as loaded.
    assert modules[1] == modules[0]


@requires_cuda
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_cuda_graphs_match_eager_and_warmed_keys_replay(tmp_path, monkeypatch, flow_map):
    write_gpu_checkpoint(tmp_path, flow_map)
    eager = load_gpu_pipeline(tmp_path, monkeypatch)
    graphed = load_gpu_pipeline(
        tmp_path,
        monkeypatch,
        cuda_graph_config=CudaGraphConfig(enable=True),
        compilation_config=CompilationConfig(resolutions=[(64, 64)]),
    )
    runner = graphed._cuda_graph_runners["transformer"]
    try:
        graphed.warmup()
        # One text-to-image graph per warmup text window; edits run outside CUDA graphs.
        assert len(runner.graphs) == len(WARMUP_TEXT_WINDOWS)
        # The 96 x 80 reference is a shape warmup never saw.
        for image in (None, png_bytes(64, 64), png_bytes(96, 80)):
            kwargs = dict(height=64, width=64, num_inference_steps=2, seed=0, image=image)
            expected = eager.forward("a red fox", **kwargs).image
            actual = graphed.forward("a red fox", **kwargs).image
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(runner.graphs) == len(WARMUP_TEXT_WINDOWS)
    finally:
        runner.clear()


@requires_cuda
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_cuda_graphs_cap_lazy_windows_and_match_eager(tmp_path, monkeypatch, flow_map):
    monkeypatch.setattr(pipeline_flux3, "MAX_LAZY_CUDA_GRAPHS", 1)
    write_gpu_checkpoint(tmp_path, flow_map)
    eager = load_gpu_pipeline(tmp_path, monkeypatch)
    graphed = load_gpu_pipeline(
        tmp_path,
        monkeypatch,
        cuda_graph_config=CudaGraphConfig(enable=True),
        compilation_config=CompilationConfig(resolutions=[(64, 64)]),
        pipeline_config={"warmup_text_windows": [240]},
    )
    runner = graphed._cuda_graph_runners["transformer"]
    try:
        graphed.warmup()
        assert len(runner.graphs) == len(WARMUP_TEXT_WINDOWS) + 1
        # 240 replays its warmup graph, 320 captures the one graph the cap allows, 400 runs
        # eagerly and 80 still replays.
        for window, num_graphs in ((240, 3), (320, 4), (400, 4), (80, 4)):
            prompt = graphed._warmup_prompt(window)
            kwargs = dict(height=64, width=64, num_inference_steps=2, seed=0)
            expected = eager.forward(prompt, **kwargs).image
            actual = graphed.forward(prompt, **kwargs).image
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert len(runner.graphs) == num_graphs
        assert sum(("flux3_after_warmup", True) in key for key in runner.graphs) == 1
    finally:
        runner.clear()


@requires_sm100
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_sol_pipeline_keeps_the_dense_prefix_and_graphs_match_eager(
    tmp_path, monkeypatch, flow_map
):
    """Steps above the cutoff and Klein Base's cached streams run dense; graphs key each phase."""
    sol = SolAttentionConfig(**SOL_SETTINGS)
    attention = AttentionConfig(backend="TRTLLM", sparse_attention_config=sol)
    write_gpu_checkpoint(tmp_path, flow_map, **HEAD_DIM_128)
    eager = load_gpu_pipeline(tmp_path, monkeypatch, attention_config=attention)
    launches = []
    primts_forward = PrimsTSBlockSparseFmha.forward

    def counted(*args, **kwargs):
        launches[-1] += 1
        return primts_forward(*args, **kwargs)

    monkeypatch.setattr(PrimsTSBlockSparseFmha, "forward", counted)
    transformer = eager.transformer
    forward, prepare = transformer.forward, transformer.prepare_static_inputs

    def recording(function):
        def call(**kwargs):
            launches.append(0)
            return function(**kwargs)

        return call

    transformer.forward, transformer.prepare_static_inputs = recording(forward), recording(prepare)
    kwargs = dict(height=256, width=256, num_inference_steps=4, seed=0)
    expected = {None: eager.forward("a red fox", **kwargs).image}
    # Static inputs are prepared at 1.0; the steps run at 1.0, 0.954, 0.874 and 0.698.
    assert len(launches) == 5 and launches[:2] == [0, 0] and all(launches[2:]), launches
    transformer.forward, transformer.prepare_static_inputs = forward, prepare

    reference = png_bytes(256, 256)
    expected[reference] = eager.forward("a red fox", image=reference, **kwargs).image
    graphed = load_gpu_pipeline(
        tmp_path,
        monkeypatch,
        attention_config=attention,
        cuda_graph_config=CudaGraphConfig(enable=True),
        compilation_config=CompilationConfig(resolutions=[(256, 256)]),
    )
    runner = graphed._cuda_graph_runners["transformer"]
    try:
        graphed.warmup()
        # Text-to-image warmup steps at 1.0 and 0.874 capture both phases per text window;
        # edits run outside CUDA graphs.
        num_graphs = 2 * len(WARMUP_TEXT_WINDOWS)
        assert len(runner.graphs) == num_graphs
        for image, image_expected in expected.items():
            actual = graphed.forward("a red fox", image=image, **kwargs).image
            torch.testing.assert_close(actual, image_expected, rtol=0, atol=0)
        assert len(runner.graphs) == num_graphs
    finally:
        runner.clear()


@requires_sm100
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_vc_attention_follows_the_denoise_schedule(tmp_path, monkeypatch, flow_map):
    """Every attention call of every step prepares VC operands at that step."""
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    quant = VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")
    write_gpu_checkpoint(tmp_path, flow_map, **HEAD_DIM_128)
    pipeline = load_gpu_pipeline(
        tmp_path,
        monkeypatch,
        attention_config=AttentionConfig(backend="TRTLLM", quant_attention_config=quant),
    )
    steps, prepare = [], visual_trtllm.prepare_vc_operands

    def recording(*args, denoise_step, **kwargs):
        steps.append(denoise_step)
        return prepare(*args, denoise_step=denoise_step, **kwargs)

    monkeypatch.setattr(visual_trtllm, "prepare_vc_operands", recording)
    output = pipeline.forward("a red fox", height=64, width=64, num_inference_steps=4, seed=0)
    assert output.image.shape == (1, 64, 64, 3)
    # Klein Base prepares its text stream once, before the first step.
    first = steps.index((0, 4))
    assert (first > 0) != flow_map and all(step is None for step in steps[:first])
    assert set(steps[first:]) == {(step, 4) for step in range(4)}
    assert pipeline.transformer.model_config.attention_metadata_state["denoise_step"] is None


@requires_cuda
@pytest.mark.parametrize("flow_map", FLOW_MAP)
def test_cache_dit_matches_uncached_at_threshold_zero_and_stays_close_when_forced(
    tmp_path, monkeypatch, flow_map
):
    kwargs = dict(height=64, width=64, num_inference_steps=8, seed=0)
    write_gpu_checkpoint(tmp_path, flow_map)
    uncached = load_gpu_pipeline(tmp_path, monkeypatch)
    expected = uncached.forward("a red fox", **kwargs).image.float()
    other_seed = uncached.forward("a red fox", **{**kwargs, "seed": 1}).image.float()
    images, cached_steps = {}, {}
    for threshold in (0.0, 1.0):
        cache = CacheDiTConfig(
            max_warmup_steps=2, residual_diff_threshold=threshold, max_continuous_cached_steps=-1
        )
        pipeline = load_gpu_pipeline(tmp_path, monkeypatch, cache_config=cache)
        try:
            outputs = [pipeline.forward("a red fox", **kwargs).image for _ in range(2)]
            stats = pipeline.cache_accelerator.get_stats()["transformer_0"]
        finally:
            pipeline.cache_accelerator.unwrap()
        # Each request refreshes the cache, so a repeated request repeats its image.
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
        images[threshold] = outputs[0].float()
        cached_steps[threshold] = {tuple(entry.cached_steps) for entry in stats}
    assert cached_steps == {0.0: {()}, 1.0: {tuple(range(2, 8))}}
    torch.testing.assert_close(images[0.0], expected, rtol=0, atol=0)
    # Forced caching changes the image, but far less than another seed does.
    error = (images[1.0] - expected).abs().mean()
    assert 0 < error < 0.5 * (other_seed - expected).abs().mean()


@requires_cuda
@pytest.mark.parametrize(
    "flow_map, sol, vc",
    [
        pytest.param(True, False, False, id="klein"),
        pytest.param(False, False, False, id="base"),
        pytest.param(True, True, False, id="klein-sol", marks=requires_sm100),
        pytest.param(False, True, False, id="base-sol", marks=requires_sm100),
        pytest.param(True, False, True, id="klein-vc", marks=requires_sm100),
        pytest.param(False, False, True, id="base-vc", marks=requires_sm100),
    ],
)
def test_cache_dit_block_graphs_match_eager_and_capture_text_to_image_only(
    tmp_path, monkeypatch, flow_map, sol, vc
):
    """Warmup captures each block a text-to-image step runs, per size, text window and phase."""
    # Two blocks per mode stack, so the second mode block reads the first one's output in place.
    write_gpu_checkpoint(tmp_path, flow_map, num_layers=2, **(HEAD_DIM_128 if sol or vc else {}))
    attention = AttentionConfig(backend="VANILLA")
    if sol:
        sparse = SolAttentionConfig(**SOL_SETTINGS)
        attention = AttentionConfig(backend="TRTLLM", sparse_attention_config=sparse)
    if vc:
        monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
        quant = VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")
        attention = AttentionConfig(backend="TRTLLM", quant_attention_config=quant)
    # SOL-Attn needs streams longer than one 64-token block. Graphs are keyed on token counts,
    # so the sizes differ in area.
    sizes = [(144, 160), (160, 160)] if sol else [(64, 64), (64, 80)]
    # Steps 2 and later skip every single block after the first.
    cache = CacheDiTConfig(
        max_warmup_steps=2, residual_diff_threshold=1.0, max_continuous_cached_steps=-1
    )
    eager = load_gpu_pipeline(tmp_path, monkeypatch, attention_config=attention, cache_config=cache)
    graphed = load_gpu_pipeline(
        tmp_path,
        monkeypatch,
        attention_config=attention,
        cache_config=cache,
        cuda_graph_config=CudaGraphConfig(enable=True),
        compilation_config=CompilationConfig(resolutions=sizes),
    )
    runners = graphed._cuda_graph_runners
    stacks = ["image_mode_blocks", "single_transformer_blocks"]
    if flow_map:
        stacks.insert(1, "txt_mode_blocks")
    height, width = sizes[0]
    long_prompt = " ".join(["fox"] * 200)

    def generate(pipeline, prompt="a red fox", steps=4, **kwargs):
        image = pipeline.forward(prompt, num_inference_steps=steps, seed=0, **kwargs).image
        stats = pipeline.cache_accelerator.get_stats()["transformer_0"]
        return image, [tuple(entry.cached_steps) for entry in stats]

    try:
        graphed.warmup()
        assert list(runners) == [
            f"transformer.{stack}.{index}"
            for stack in stacks
            for index in range(len(getattr(graphed.transformer, stack)))
        ]
        # The second warmup step is past SOL's dense prefix and VC's V-Smooth window.
        num_phases = 2 if sol or vc else 1
        num_graphs = len(sizes) * len(WARMUP_TEXT_WINDOWS) * num_phases
        assert {len(runner.graphs) for runner in runners.values()} == {num_graphs}
        req = make_request(height=height, width=width)
        graphed.prepare_request(req)
        assert graphed.request_warmup_cache_key(req) in graphed._warmed_up_shapes
        req.prompt = [long_prompt]
        assert graphed.request_warmup_cache_key(req) not in graphed._warmed_up_shapes

        requests = [dict(height=h, width=w) for h, w in sizes]
        # A warmed edit size and one warmup never saw.
        requests += [
            dict(image=png_bytes(width, height)),
            dict(image=png_bytes(width + 32, height)),
        ]
        long_request = dict(prompt=long_prompt, height=height, width=width)
        if vc and not flow_map:
            # Both CFG samples in one text window run as one call, so VC keeps the same token
            # grouping with and without graphs.
            long_request["negative_prompt"] = long_prompt
        requests.append(long_request)
        with patch.object(logger, "warning_once") as warning_once:
            for kwargs in requests:
                expected, expected_steps = generate(eager, **kwargs)
                actual, steps = generate(graphed, **kwargs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                assert steps == expected_steps and set(steps) == {(2, 3)}
        # Only the long prompt runs blocks without graphs. Each block logs its inputs once per
        # SOL or VC phase; the blocks of a stack share them.
        logged = [call for call in warning_once.call_args_list if "CUDA graphs" in call.args[0]]
        assert len(logged) == len(runners) * num_phases
        assert len({call.kwargs["key"] for call in logged}) == len(stacks) * num_phases
        assert {len(runner.graphs) for runner in runners.values()} == {num_graphs}

        if vc:
            # 20 steps reach VC phases 1 (steps 1 to 3) and 2 (step 4), which the 2-step warmup
            # did not capture: those steps run their blocks eagerly at captured shapes.
            expected, expected_steps = generate(eager, steps=20, height=height, width=width)
            modes, prepare = [], visual_trtllm.prepare_vc_operands

            def recording(*args, mode=None, **kwargs):
                modes.append(mode)
                return prepare(*args, mode=mode, **kwargs)

            monkeypatch.setattr(visual_trtllm, "prepare_vc_operands", recording)
            with patch.object(logger, "warning_once") as warning_once:
                actual, steps = generate(graphed, steps=20, height=height, width=width)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert steps == expected_steps and set(steps) == {tuple(range(2, 20))}
            # The eager calls name the preprocessor path of their phase, as the graphs do.
            assert {"keep", "warm"} <= set(modes)
            logged = [call for call in warning_once.call_args_list if "CUDA graphs" in call.args[0]]
            assert {dict(call.kwargs["key"][1])["vc_smooth_phase"] for call in logged} == {1, 2}
            assert {len(runner.graphs) for runner in runners.values()} == {num_graphs}
    finally:
        for runner in runners.values():
            runner.clear()
        eager.cache_accelerator.unwrap()
        graphed.cache_accelerator.unwrap()
