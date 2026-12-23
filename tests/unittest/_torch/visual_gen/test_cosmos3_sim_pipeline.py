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
"""Cosmos3 Nano Sim: checkpoint dispatch, the declared rollout settings, the serving
config, the sizing of the K/V pool and the requests the rollout takes."""

import inspect
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, call

import pytest
import torch
from cosmos3_fixtures import bare_resolver, rollout_config
from cosmos3_fixtures import sim_settings as fixture_sim_settings
from diffusers import FlowMatchEulerDiscreteScheduler

from tensorrt_llm._torch.visual_gen.attention.backends.interface import (
    AttentionBackend,
    AttentionTensorLayout,
)
from tensorrt_llm._torch.visual_gen.cache import PagedRolloutKVCache, RolloutSpec
from tensorrt_llm._torch.visual_gen.models.cosmos3 import pipeline_sim
from tensorrt_llm._torch.visual_gen.models.cosmos3.parameter_resolver import (
    Cosmos3Embodiment,
    Cosmos3RolloutSettings,
    ParameterResolver,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniMoTPipeline
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_sim import (
    KV_TOKENS_PER_PAGE,
    PIPELINE_CONFIG_DEFAULTS,
    SIM_EXTRA_PARAMS,
    Cosmos3SimPipeline,
    domain_runs,
    largest_tier_frame,
    split_row_domain_ids,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sampling import (
    Cosmos3SamplingPolicy,
    FixedStochasticSchedule,
    SamplingSchedule,
)
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.params import MediaRef, VisualGenParams, validate_visual_gen_params

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30


def _tiny_cosmos_pretrained(*, action_gen=False):
    return SimpleNamespace(
        action_dim=16,
        action_gen=action_gen,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=0,
        num_attention_heads=4,
        num_embodiment_domains=32,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        latent_channel=48,
        latent_patch_size=2,
        timestep_scale=0.001,
        base_fps=24,
        unified_3d_mrope_temporal_modality_margin=15000,
        enable_fps_modulation=True,
        rms_norm_eps=1e-6,
        rope_theta=5000000,
        rope_scaling={"mrope_section": [2, 1, 1], "rope_type": "default"},
    )


@pytest.mark.parametrize(
    "mode,width,source_width,accepted",
    [
        ("text", 64, None, False),
        ("text", 96, None, True),
        ("text", 97, None, True),
        ("text", 1, None, False),
        ("image", 97, 96, True),
        ("image", 96, 96, True),
        ("action", 96, 80, False),
        ("action", 96, 96, True),
        ("action", 112, 96, False),
    ],
)
def test_request_resolution_checks_parallel_vae(
    monkeypatch, tmp_path, mode, width, source_width, accepted
):
    from io import BytesIO
    from unittest.mock import MagicMock

    from cosmos3_fixtures import write_checkpoint_files
    from diffusers import UniPCMultistepScheduler
    from PIL import Image

    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.models.cosmos3 import pipeline_cosmos3
    from tensorrt_llm._torch.visual_gen.models.wan.wan_vae import WanVAE, WanVAEConfig
    from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent

    pretrained = _tiny_cosmos_pretrained(action_gen=True)
    write_checkpoint_files(
        tmp_path,
        {
            "transformer/config.json": vars(pretrained),
            "config.json": {"model": {"config": {"vlm_config": {"use_system_prompt": False}}}},
        },
        vae=True,
    )
    UniPCMultistepScheduler().save_config(tmp_path / "scheduler")
    vae = WanVAE(
        WanVAEConfig(
            base_dim=4,
            z_dim=48,
            dim_mult=[1] * 5,
            num_res_blocks=1,
            temperal_downsample=[False, True, True, False],
            scale_factor_spatial=16,
            latents_mean=[0.0] * 48,
            latents_std=[1.0] * 48,
        )
    )
    monkeypatch.setattr(pipeline_cosmos3, "load_wan_vae", lambda *args, **kwargs: vae)
    monkeypatch.setenv("TRTLLM_DISABLE_COSMOS3_GUARDRAILS", "1")
    monkeypatch.setattr(
        pipeline_cosmos3,
        "TRTLLM_DISABLE_COSMOS3_GUARDRAILS",
        pipeline_cosmos3.TRTLLM_DISABLE_COSMOS3_GUARDRAILS,
    )
    group = object()
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 3)
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda pg=None: 3 if pg is group else 4
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "Event", MagicMock())
    config = DiffusionPipelineConfig(
        device="cpu",
        model_configs={"transformer": DiffusionModelConfig(pretrained_config=pretrained)},
        parallel=dict(parallel_vae_size=3),
        visual_gen_mapping=SimpleNamespace(vae_ranks=[0, 1, 2], vae_group=group),
    )
    pipeline = Cosmos3OmniMoTPipeline(config)
    pipeline._read_checkpoint_settings(str(tmp_path))
    pipeline.load_standard_components(
        str(tmp_path), torch.device("cpu"), skip_components=[PipelineComponent.TOKENIZER]
    )
    pipeline.setup_parallel_vae()
    encoded_pixels = []

    def encode_boundary(video):
        encoded_pixels.append(tuple(video.shape[-2:]))
        latent = torch.zeros(
            1,
            48,
            (video.shape[2] - 1) // pipeline.vae_scale_factor_temporal + 1,
            video.shape[-2] // pipeline.vae_scale_factor_spatial,
            video.shape[-1] // pipeline.vae_scale_factor_spatial,
            device=video.device,
            dtype=video.dtype,
        )
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    monkeypatch.setattr(pipeline.vae, "encode", encode_boundary)
    if mode == "text":
        monkeypatch.setattr(
            pipeline, "_tokenize_prompt", MagicMock(side_effect=RuntimeError("tokenizer reached"))
        )
    else:
        tokens = torch.zeros((1, 1), dtype=torch.long)
        mask = torch.ones_like(tokens)
        monkeypatch.setattr(pipeline, "_tokenize_prompt", MagicMock(return_value=(tokens, mask)))
        monkeypatch.setattr(
            pipeline, "_denoise_request", MagicMock(side_effect=RuntimeError("denoise reached"))
        )
    reference = None
    if source_width is not None:
        image = BytesIO()
        Image.new("RGB", (source_width, 32)).save(image, format="PNG")
        reference = MediaRef(content=image.getvalue(), format="bytes")
    extra_params = None
    if mode == "action":
        extra_params = {
            "action_mode": "forward_dynamics",
            "domain_name": "bridge_orig_lerobot",
            "raw_action_dim": 10,
            "action_chunk_size": 16,
            "action_resolution": 480,
            "action": [[0.0] * 10 for _ in range(16)],
            "use_guardrails": False,
        }
    params = VisualGenParams(
        height=32,
        width=width,
        num_frames=33,
        num_inference_steps=1,
        seed=0,
        image_reference=reference,
        extra_params=extra_params,
    )
    req = SimpleNamespace(prompt=["a landscape"], params=params)
    if accepted:
        with pytest.raises(
            RuntimeError, match="tokenizer reached" if mode == "text" else "denoise reached"
        ):
            pipeline.infer(req)
        if mode != "text":
            assert encoded_pixels == [(32, 96)]
    else:
        with pytest.raises(ValueError, match="Parallel VAE split extent"):
            pipeline.infer(req)
        assert encoded_pixels == []


def test_sim_prompt_only_one_frame_keeps_request(monkeypatch):
    from diffusers import UniPCMultistepScheduler

    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig

    config = DiffusionPipelineConfig(
        device="cpu",
        model_configs={
            "transformer": DiffusionModelConfig(
                pretrained_config=_tiny_cosmos_pretrained(action_gen=False)
            )
        },
        parallel=dict(parallel_vae_size=1),
    )
    monkeypatch.setattr(Cosmos3SimPipeline, "_check_attention_backend", lambda self: None)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    pipeline = Cosmos3SimPipeline(config)
    pipeline.resolver = bare_resolver("qwen3")
    pipeline.sim = sim_settings(CHECKPOINT_BLOCK)
    pipeline.vae_scale_factor_temporal = 4
    pipeline.scheduler = UniPCMultistepScheduler()
    pipeline._base_scheduler = pipeline.scheduler
    monkeypatch.setattr(
        pipeline, "_prompt_ids", Mock(side_effect=RuntimeError("tokenizer reached"))
    )
    with pytest.raises(RuntimeError, match="tokenizer reached"):
        pipeline.forward(
            prompt="a landscape",
            height=32,
            width=96,
            num_frames=1,
            num_inference_steps=1,
            guidance_scale=1.0,
            use_guardrails=False,
        )


EXAMPLE_CONFIG = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "visual_gen"
    / "configs"
    / "cosmos3-nano-sim-1gpu.yaml"
)

# conditioning blocks as the two export schemas write them
CONDITIONING_SCHEMA_3 = {
    "mode": "action",
    "action_tokens_per_frame": 4,
    "default_embodiment": "agibotworld",
    "embodiments": {
        "agibotworld": {"domain_id": 15, "raw_action_dim": 29},
        "camera_pose": {"domain_id": 2, "raw_action_dim": 9},
    },
}
CONDITIONING_SCHEMA_5 = {
    "mode": "action",
    "action_tokens_per_frame": 4,
    "default_embodiment": "agibotworld",
    "input_contract": {"action_dim": 59},
    "embodiments": {
        "agibotworld": {"domain_id": 15, "input_action_dim": 59},
        "abc_yam": {"domain_id": 16, "input_action_dim": 59},
        "camera_pose": {"domain_id": 2},
    },
}

CHECKPOINT_BLOCK = {
    "chunk_size": 4,
    "window_frames": 96,
    "sink_frames": 0,
    "text_cache_max_len": 512,
    "video_temporal_causal": True,
    "fixed_step_sampler_config": {
        "sample_type": "sde",
        "t_list": [1.0, 0.9375, 0.8333333333333334, 0.625],
    },
    "conditioning": CONDITIONING_SCHEMA_5,
}


def sim_settings(sim_block, **settings) -> Cosmos3RolloutSettings:
    """The fixture's rollout settings; the training config declares the 480 tier unless
    the caller names another (``None``: no tier)."""
    return fixture_sim_settings(sim_block, **{"resolution": "480", **settings})


def test_checkpoint_resolves_to_the_sim_pipeline(tmp_path):
    """The exact class name wins over the ``"Cosmos3" in class_name`` fallback that
    would otherwise load the causal checkpoint into the bidirectional pipeline."""
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Cosmos3NanoSimBimanualPipeline"})
    )
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "Cosmos3NanoSimBimanualPipeline"
    entry = PIPELINE_REGISTRY["Cosmos3NanoSimBimanualPipeline"]
    assert entry.pipeline_cls is Cosmos3SimPipeline
    assert "nvidia/Cosmos3-Nano-Sim-Bimanual" in entry.hf_ids


@pytest.mark.parametrize("chunk_frames", [1, 2, 4])
def test_chunks_are_frame_zero_then_whole_groups(chunk_frames):
    """Frame 0 is a chunk of its own, then ``chunk_frames`` at a time; the last chunk
    is cut to what is left, and its first frame is known without listing the chunks."""
    s = sim_settings(dict(CHECKPOINT_BLOCK, chunk_size=chunk_frames))
    assert s.chunk_ranges(1) == [(0, 1)]
    assert s.chunk_ranges(1 + 2 * chunk_frames)[-1] == (1 + chunk_frames, 1 + 2 * chunk_frames)
    if chunk_frames > 1:
        assert s.chunk_ranges(2 + chunk_frames)[-1] == (1 + chunk_frames, 2 + chunk_frames)
    for n in range(1, 30):
        ranges = s.chunk_ranges(n)
        assert ranges[0] == (0, 1) and ranges[-1][1] == n
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
        assert all(f1 - f0 == chunk_frames for f0, f1 in ranges[1:-1])
        assert s.last_chunk_start(n) == ranges[-1][0]
    # every chunk length some rollout has, and no other
    lengths = {f1 - f0 for n in range(1, 30) for f0, f1 in s.chunk_ranges(n)}
    assert set(s.chunk_lengths()) == lengths


def test_window_tokens_invert_the_pool_size():
    """``window_tokens_for`` gives the largest window ``pool_tokens_for`` fits in a pool;
    a pool too small for the rest of the spec leaves none."""
    tpp = KV_TOKENS_PER_PAGE
    spec = RolloutSpec(
        window_tokens=1,
        max_staged_tokens=4 * 394,
        causal_blocks={394: 4, 788: 1},
        max_pin_tokens=520,
    )
    # The spec's own window is ignored; the smallest pool is one with a one-token window.
    least = PagedRolloutKVCache.pool_tokens_for(spec, tokens_per_page=tpp)
    for pool in range(least, least + 40 * tpp, tpp):
        window = PagedRolloutKVCache.window_tokens_for(pool, spec, tokens_per_page=tpp)
        fits = replace(spec, window_tokens=window)
        assert PagedRolloutKVCache.pool_tokens_for(fits, tokens_per_page=tpp) <= pool
        wider = replace(spec, window_tokens=window + 1)
        assert PagedRolloutKVCache.pool_tokens_for(wider, tokens_per_page=tpp) > pool
    assert PagedRolloutKVCache.window_tokens_for(least - tpp, spec, tokens_per_page=tpp) == 0


def test_settings_require_the_checkpoint_keys():
    with pytest.raises(ValueError, match="Not a Cosmos3 Sim checkpoint"):
        sim_settings(None)
    minimal = {"fixed_step_sampler_config": {"t_list": [1.0, 0.5]}}
    with pytest.raises(ValueError, match="cannot resolve"):
        sim_settings(minimal)


def test_settings_read_the_embodiment_table():
    s3 = sim_settings(dict(CHECKPOINT_BLOCK, conditioning=CONDITIONING_SCHEMA_3))
    assert s3.embodiments["agibotworld"] == Cosmos3Embodiment(domain_id=15, action_dim=29)
    assert s3.default_embodiment == "agibotworld"
    s5 = sim_settings(CHECKPOINT_BLOCK)
    assert s5.embodiments["agibotworld"] == Cosmos3Embodiment(domain_id=15, action_dim=59)
    assert s5.embodiments["abc_yam"] == Cosmos3Embodiment(domain_id=16, action_dim=59)
    # width missing per embodiment: the contract's width applies
    assert s5.embodiments["camera_pose"] == Cosmos3Embodiment(domain_id=2, action_dim=59)
    assert s5.default_embodiment == "agibotworld"


def test_resolve_embodiment_completes_and_guards_a_request():
    s = sim_settings(CHECKPOINT_BLOCK)
    assert s.resolve_embodiment("AgiBotWorld", None, None) == ("agibotworld", 15, 59)
    assert s.resolve_embodiment(None, 16, None) == ("abc_yam", 16, 59)
    assert s.resolve_embodiment(None, None, None) == ("agibotworld", 15, 59)
    assert s.resolve_embodiment("agibotworld", 15, 59) == ("agibotworld", 15, 59)
    with pytest.raises(ValueError, match="raw_action_dim=29 contradicts"):
        s.resolve_embodiment("agibotworld", None, 29)
    with pytest.raises(ValueError, match="domain_id=3 contradicts"):
        s.resolve_embodiment("agibotworld", 3, None)
    # an embodiment the checkpoint does not list is left alone
    assert s.resolve_embodiment("droid_lerobot", None, 8) == ("droid_lerobot", None, 8)
    assert s.resolve_embodiment(None, 7, None) == (None, 7, None)


def test_settings_window_and_envelope():
    """A checkpoint may leave the window to the pipeline (``null``); the default
    warmup shape is the largest frame of the resolution tier the checkpoint declares,
    and nothing stands in for a tier it does not declare."""
    s = sim_settings(dict(CHECKPOINT_BLOCK, window_frames=None, sink_frames=0))
    assert s.history_frames is None
    assert s.resolution == "480" and largest_tier_frame(s.resolution) == (640, 640)
    assert largest_tier_frame("256") == (256, 320)
    for tier in (None, "1080"):
        with pytest.raises(ValueError, match="compilation_config.resolutions"):
            largest_tier_frame(sim_settings(CHECKPOINT_BLOCK, resolution=tier).resolution)


def test_serving_window_replaces_the_checkpoint_window():
    """A serving value replaces the checkpoint's and an unset one keeps it: sinks alone
    come out of the checkpoint's 96 frames."""
    s = sim_settings(dict(CHECKPOINT_BLOCK, sink_frames=4), inference_size=None, sink_frames=None)
    assert (s.inference_size, s.history_frames, s.sink_frames) == (96, 91, 4)
    s = sim_settings(dict(CHECKPOINT_BLOCK, sink_frames=4), inference_size=64)
    assert (s.history_frames, s.sink_frames) == (59, 4)
    s = sim_settings(CHECKPOINT_BLOCK, sink_frames=8)
    assert (s.history_frames, s.sink_frames) == (87, 8)
    # The serving config's values are whole numbers too.
    with pytest.raises(ValueError, match="kv_cache_inference_size .* whole number"):
        sim_settings(CHECKPOINT_BLOCK, inference_size=64.9, sink_frames=8)
    with pytest.raises(ValueError, match="attention_sink_size .* whole number"):
        sim_settings(CHECKPOINT_BLOCK, inference_size=64, sink_frames=True)


def test_training_config_window_beats_the_block():
    """The training config's window counts the sinks and the frame itself; a ``null``
    there is full history whatever the block says."""
    config = rollout_config(
        CHECKPOINT_BLOCK, model_config={"kv_cache_inference_size": 64, "attention_sink_size": 8}
    )
    s = config.require_rollout()
    assert (s.history_frames, s.sink_frames) == (55, 8)
    config = rollout_config(CHECKPOINT_BLOCK, model_config={"kv_cache_inference_size": None})
    assert config.require_rollout().history_frames is None


class _Backend(AttentionBackend):
    """An attention backend as the constructor's check sees it."""

    preferred_layout = AttentionTensorLayout.NHD

    def forward(self, q, k=None, v=None, **kwargs):
        raise NotImplementedError


class _CacheBackend(_Backend):
    """A backend with a K/V cache path, which a quantized or sparse configuration
    turns off."""

    def __init__(self, reads_cache=True):
        self.reads_cache = reads_cache

    def support_kv_cache(self):
        return self.reads_cache


class _Layout(_Backend):
    """A parallel layout around a backend, without a K/V cache path of its own."""

    def __init__(self, inner):
        self.inner_backend = inner


def test_serving_config_reaches_the_pipeline(tmp_path, monkeypatch):
    """The ``pipeline_config`` keys, from the user to the pipeline: the loader
    checks them against the registered defaults and fills in the unset ones, the
    constructor takes the cache's share of memory and the decode GPU, reading the
    checkpoint's settings applies the window to its rollout, and loading puts a second
    VAE on the decode GPU, which leaves the first one with its encoder alone. A config
    the rollout cannot run is refused before the model is built, or by the constructor
    where the built model has to answer; a window the checkpoint cannot take when its
    settings are read, before any weight. The generic constructor, settings and
    component loading are replaced by the little of them the Sim pipeline builds on."""
    assert PIPELINE_REGISTRY["Cosmos3NanoSimBimanualPipeline"].defaults == PIPELINE_CONFIG_DEFAULTS
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Cosmos3NanoSimBimanualPipeline"})
    )
    checkpoint_dir = str(tmp_path)

    built = []

    serving = SimpleNamespace(
        mapping=None, backend=_CacheBackend(), backend_name="CUDNN", offloaded=[]
    )
    loaded_vaes = []

    def generic_init(self, pipeline_config):
        built.append(pipeline_config)
        torch.nn.Module.__init__(self)
        self.pipeline_config = pipeline_config
        self.vae = None
        self.offloader = SimpleNamespace(requested_components=lambda: serving.offloaded)
        attention = SimpleNamespace(attn=serving.backend, attn_backend=serving.backend_name)
        self.transformer = SimpleNamespace(gen_layers=[SimpleNamespace(cross_attention=attention)])

    def generic_settings(self, checkpoint_dir):
        self._resolver = ParameterResolver("qwen3", rollout_config(CHECKPOINT_BLOCK), log=False)

    def generic_load(self, checkpoint_dir, device, skip_components=None):
        if not skip_components:
            self.vae = self._load_vae(checkpoint_dir, device)

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "__init__", generic_init)
    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_read_checkpoint_settings", generic_settings)
    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "load_standard_components", generic_load)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    def load_vae(self, checkpoint_dir, device):
        vae = SimpleNamespace(device=device, has_decoder=True)
        vae.release_decoder = lambda: setattr(vae, "has_decoder", False)
        loaded_vaes.append(vae)
        return vae

    monkeypatch.setattr(Cosmos3SimPipeline, "_load_vae", load_vae)

    transformer_config = SimpleNamespace(
        quant_config=None,
        force_dynamic_quantization=False,
        dynamic_weight_quant=False,
        attention=SimpleNamespace(quant_attention_config=None, sparse_attention_config=None),
    )

    def load(skip_components=None, parallel_vae_size=1, **pipeline_config):
        args = VisualGenArgs(model=checkpoint_dir, pipeline_config=pipeline_config)
        settings = PipelineLoader(args, device="cpu")._resolve_pipeline_config(checkpoint_dir)
        config = SimpleNamespace(
            extra_attrs=settings,
            parallel=SimpleNamespace(parallel_vae_size=parallel_vae_size),
            model_configs={"transformer": transformer_config},
            visual_gen_mapping=serving.mapping,
        )
        pipe = Cosmos3SimPipeline(config)
        # The rollout settings come from the checkpoint, which is not read yet.
        with pytest.raises(RuntimeError, match="the checkpoint has not been loaded yet"):
            _ = pipe.sim
        pipe._read_checkpoint_settings(checkpoint_dir)
        pipe.load_standard_components(checkpoint_dir, torch.device("cuda:0"), skip_components)
        return pipe

    # Nothing set: the registered defaults, the checkpoint's own window, one VAE.
    pipe = load()
    assert pipe._kv_fraction == PIPELINE_CONFIG_DEFAULTS["kv_cache_free_gpu_memory_fraction"]
    assert (pipe.sim.history_frames, pipe.sim.sink_frames) == (95, 0)
    assert pipe._decode_device is None and pipe._decode_vae is None
    assert pipe.vae.has_decoder

    pipe = load(
        kv_cache_free_gpu_memory_fraction=0.5,
        kv_cache_inference_size=64,
        attention_sink_size=8,
        vae_decode_device="cuda:1",
    )
    assert pipe._kv_fraction == 0.5
    assert (pipe.sim.history_frames, pipe.sim.sink_frames) == (55, 8)
    assert pipe.vae.device == torch.device("cuda:0")
    assert pipe._decode_vae.device == torch.device("cuda:1")
    # Every chunk is decoded on the decode GPU: the rollout's GPU keeps no decoder.
    assert pipe._decode_vae.has_decoder and not pipe.vae.has_decoder
    # A rank that loads no VAE gets none for the decode GPU either.
    assert load(["vae"], vae_decode_device="cuda:1")._decode_vae is None

    assert load(kv_cache_free_gpu_memory_fraction=1)._kv_fraction == 1.0
    with pytest.raises(ValueError, match="the GPU the rollout runs on"):
        load(vae_decode_device="cuda:0")
    with pytest.raises(ValueError, match="Unknown pipeline_config keys"):
        load(kv_cache_fraction=0.5)

    # Values of the serving config that need nothing else to be judged: refused before
    # the model is built.
    built.clear()
    for fraction in (0, -0.5, 1.5, None, "0.5", True):
        with pytest.raises(
            ValueError, match=r"kv_cache_free_gpu_memory_fraction must be in \(0, 1\]"
        ):
            load(kv_cache_free_gpu_memory_fraction=fraction)
    with pytest.raises(ValueError, match="vae_decode_device must be a CUDA device"):
        load(vae_decode_device="cpu")
    with pytest.raises(ValueError, match="vae_decode_device 'gpu1' names no device"):
        load(vae_decode_device="gpu1")
    with pytest.raises(ValueError, match=r"'cuda:2', and this process sees 2 CUDA device"):
        load(vae_decode_device="cuda:2")
    monkeypatch.setenv("TRTLLM_USE_DIFFUSER_VAE", "1")
    with pytest.raises(ValueError, match="no Diffusers implementation; unset TRTLLM_USE_DIFF"):
        load()
    monkeypatch.delenv("TRTLLM_USE_DIFFUSER_VAE")
    assert not built

    # What the built model has to answer, without its weights: whether its attention
    # reads the K/V cache, and whether the decode GPU gets the chunks during the rollout.
    loaded_vaes.clear()
    for backend, name, message in (
        (_Backend(), "VANILLA", "the VANILLA backend does not; set attention_config.backend"),
        (
            _Layout(_CacheBackend()),
            "TRTLLM",
            r"the _Layout layout of parallel attention does not; use Ulysses",
        ),
        (
            _CacheBackend(reads_cache=False),
            "CUDNN",
            "the CUDNN backend does not with attention_config.quant_attention_config set",
        ),
    ):
        serving.backend, serving.backend_name = backend, name
        transformer_config.attention.quant_attention_config = (
            SimpleNamespace(ignore_steps=[]) if name == "CUDNN" else None
        )
        with pytest.raises(ValueError, match=f"attends over a K/V cache, and {message}"):
            load()
    transformer_config.attention.quant_attention_config = None
    serving.backend, serving.backend_name = _CacheBackend(), "CUDNN"
    for conflict in (dict(parallel_vae_size=2), dict(offloaded=["vae"])):
        serving.offloaded = conflict.pop("offloaded", [])
        with pytest.raises(ValueError, match="needs the chunks decoded during the rollout"):
            load(vae_decode_device="cuda:1", **conflict)
    serving.offloaded = []
    # A window the checkpoint's rollout cannot take is refused when the checkpoint's
    # settings are read, which is before its weights.
    with pytest.raises(ValueError, match="200 attention sinks leave no recent frame"):
        load(attention_sink_size=200)
    assert not loaded_vaes

    # The prompt tower's MLPs all-reduce under tensor parallelism, and the rollout
    # writes the prompt's K/V on each rank alone. Refused before the model is built.
    serving.mapping = SimpleNamespace(tp_size=1, cfg_size=1)
    assert load().sim is not None
    serving.mapping = SimpleNamespace(tp_size=2, cfg_size=1)
    built.clear()
    with pytest.raises(ValueError, match=r"does not support tensor parallelism \(tp_size=2\)"):
        load()
    # A rollout has one prompt, so CFG ranks would each run the same rollout.
    serving.mapping = SimpleNamespace(tp_size=1, cfg_size=2)
    with pytest.raises(ValueError, match=r"does not support CFG parallelism \(cfg_size=2\)"):
        load()
    assert not built
    serving.mapping = None

    # The rollout runs every step at one precision: a per-step exclusion from
    # quantization is refused, an empty list is not one.
    transformer_config.quant_config = SimpleNamespace(layer_quant_mode=None, ignore_steps=[0])
    with pytest.raises(ValueError, match=r"does not support quant_config.ignore_steps \(\[0\]\)"):
        load()
    transformer_config.quant_config = SimpleNamespace(layer_quant_mode=None, ignore_steps=[])
    transformer_config.attention.quant_attention_config = SimpleNamespace(ignore_steps=[0])
    with pytest.raises(ValueError, match=r"quant_attention_config.ignore_steps \(\[0\]\)"):
        load()
    assert not built
    transformer_config.attention.quant_attention_config = SimpleNamespace(ignore_steps=[])
    assert load().sim is not None
    transformer_config.attention.quant_attention_config = None
    built.clear()

    # A statically quantized FP8 checkpoint keeps Q, K and V as separate projections,
    # which the chunk forward does not read. Refused before the model is built.
    transformer_config.quant_config = SimpleNamespace(
        layer_quant_mode=SimpleNamespace(has_fp8_qdq=lambda: True)
    )
    with pytest.raises(ValueError, match="does not support static FP8"):
        load()
    assert not built
    transformer_config.force_dynamic_quantization = True
    assert load().sim is not None


def test_example_config_sets_the_reference_window(tmp_path):
    """The shipped 1-GPU config loads, sets only ``pipeline_config`` keys the Sim
    pipeline registers, and gives the checkpoint the reference window: 8 sinks and the
    55 frames before a frame."""
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Cosmos3NanoSimBimanualPipeline"})
    )
    checkpoint_dir = str(tmp_path)
    args = VisualGenArgs.from_yaml(EXAMPLE_CONFIG, model=checkpoint_dir)
    settings = PipelineLoader(args, device="cpu")._resolve_pipeline_config(checkpoint_dir)
    assert settings == {
        "kv_cache_free_gpu_memory_fraction": 0.9,
        "kv_cache_inference_size": 64,
        "attention_sink_size": 8,
        "vae_decode_device": None,
        "deco_reuse_basis": False,
    }
    s = sim_settings(
        CHECKPOINT_BLOCK,
        inference_size=settings["kv_cache_inference_size"],
        sink_frames=settings["attention_sink_size"],
    )
    assert (s.history_frames, s.sink_frames) == (55, 8)
    # The rollout attends over a paged K/V cache; these are the backends that read one.
    assert args.attention_config.backend in ("CUDNN", "TRTLLM")


def _envelope_pipe(window_frames=None, pool_history=None, tokens_per_frame=394):
    """A pipeline whose pool holds ``pool_history`` frames at ``tokens_per_frame``
    (394: 832x480), or no pool yet."""
    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
    pipe.sim = sim_settings(dict(CHECKPOINT_BLOCK, window_frames=window_frames))
    pipe.vae_scale_factor_temporal = 4
    pipe.vae_scale_factor_spatial = 16
    pipe.transformer = SimpleNamespace(
        _pad_to_patch_size=lambda h, w: ((h + 1) // 2, (w + 1) // 2, 0, 0)
    )
    pipe._pool_tokens = (
        None
        if pool_history is None
        else pipe.pool_tokens_for_history(pool_history, tokens_per_frame)
    )
    pipe._pool_settled = pool_history is not None
    pipe.sampling = Cosmos3SamplingPolicy(
        fixed_sigmas=tuple(CHECKPOINT_BLOCK["fixed_step_sampler_config"]["t_list"])
    )
    pipe._is_warmup = False
    pipe._measured_tokens_per_frame = set()
    pipe._measuring_pool_builds = 0
    pipe._warmed_frame_sizes = set()
    pipe._warmed_specs = set()
    pipe._warmed_up_shapes = set()
    return pipe


def _sizing_pipe(fraction=0.5, **envelope):
    """``_envelope_pipe`` with what sizes a pool: the cache's share of the free memory
    and the K/V geometry. 2 layers of 4 heads by 8 values in bfloat16: the K and V of
    one token take 256 bytes."""
    pipe = _envelope_pipe(**envelope)
    layer = SimpleNamespace(cross_attention=SimpleNamespace(head_dim=8))
    pipe.transformer.gen_layers = [layer, layer]
    pipe.transformer.cache_kv_heads = 4
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    pipe._kv_fraction = fraction
    pipe._kv_cache = None
    pipe._cuda_graph_runners = {}
    pipe._device = torch.device("cpu")
    pipe._nccl_window_tensor_scope_anchor = lambda: None
    return pipe


class _FakePool:
    """Stands in for the K/V page pool a rollout builds: its size and whether it was
    shut down."""

    def __init__(self, pool_tokens, pool_bytes):
        self.pool_tokens = pool_tokens
        self.pool_bytes = pool_bytes
        self.is_shut_down = False

    def shutdown(self):
        self.is_shut_down = True


def _fake_gpu_memory(monkeypatch, *, total, free, reserved, reserved_peak, resets=None):
    """Replace the device's memory counters, and the device calls warmup makes around
    reading them, so the pool is sized without a GPU. ``reserved`` and
    ``reserved_peak`` are what the torch allocator holds now and held at most.
    ``resets`` is called whenever the peak is reset."""
    for name in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda *args, **kwargs: resets and resets()
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args, **kwargs: (free, total))
    # What torch had allocated at its peak is less than what it held: the difference is
    # the allocator's cache, which the device does not have free either.
    stats = {
        "reserved_bytes.all.current": reserved,
        "reserved_bytes.all.peak": reserved_peak,
        "allocated_bytes.all.peak": reserved_peak - 9 * GIB,
    }
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *args, **kwargs: stats)


def _stub_warm_request(monkeypatch, pool_bytes):
    """Replace the warm request with what it does to the pool: its rollout makes the
    measuring pool hold it, then builds a pool of ``_pool_tokens`` tokens, taking
    ``pool_bytes`` of the device, unless one is resident. Returns the list each
    request appends its ``(pool, shape)`` to."""
    runs = []

    def warm_request(self, height, width, num_frames, steps):
        if not self._pool_settled:
            self._fit_measuring_pool(
                self._tokens_per_frame(height, width), self._latent_frames(num_frames)
            )
        if self._kv_cache is None:
            self._kv_cache = _FakePool(self._pool_tokens, pool_bytes)
        runs.append((self._kv_cache, (height, width, num_frames)))

    monkeypatch.setattr(Cosmos3SimPipeline, "_run_warmup", warm_request)
    return runs


def test_full_history_that_does_not_fit_is_refused():
    _envelope_pipe().check_envelope(480, 832, 1801)  # pool not sized yet: nothing to refuse
    pipe = _envelope_pipe(pool_history=225)
    assert pipe._history_frames_for(394) == 225
    # The last chunk reads the frames before it. 229 latent frames end with a chunk
    # that starts at frame 225; 230 end with one that starts at 229.
    pipe.check_envelope(480, 832, 913)
    with pytest.raises(ValueError, match="917 pixel frames reads 229 latent frames.*holds 225"):
        pipe.check_envelope(480, 832, 917)
    # A larger frame has more tokens, so the same pool holds fewer frames of it; a
    # smaller picture has fewer, and the check counts the picture, not its canvas.
    assert pipe._history_frames_for(404) < 225
    with pytest.raises(ValueError, match="full history"):
        pipe.check_envelope(640, 640, 913)
    assert pipe._tokens_per_frame(360, 640) == 4 + 11 * 20
    pipe.check_envelope(360, 640, 1201)


def test_history_for_pool_is_exact():
    """The closed form agrees with the page formula: the most frames that fit, and one
    more does not, for pools of every size and two frame geometries."""
    pipe = _envelope_pipe()
    for tokens_per_frame in (394, 404):
        for pool_pages in range(1, 400, 7):
            pipe._pool_tokens = pool_pages * 32

            def fits(frames):
                return pipe.pool_tokens_for_history(frames, tokens_per_frame) <= pipe._pool_tokens

            h = pipe._history_frames_for(tokens_per_frame)
            if h == 0:
                assert not fits(1)
            else:
                assert fits(h) and not fits(h + 1)


@pytest.mark.parametrize("chunk_frames", [1, 2, 3, 4])
def test_rollout_spec_declares_the_blocks_the_rollout_plans(chunk_frames):
    """The cache spec declares, for each causal block size, the most blocks a forward of
    any rollout plans: a denoising step is one block of its whole chunk, the clean pass
    of a committed chunk one block per frame. Equality in both directions: a block the
    spec lacks cannot be planned, and one it declares for nothing takes private pages
    out of the history."""
    pipe = _envelope_pipe()
    pipe.sim = sim_settings(dict(CHECKPOINT_BLOCK, chunk_size=chunk_frames))
    tokens_per_frame = 394
    planned: dict[int, int] = {}
    for num_latent_frames in range(1, 4 * chunk_frames + 3):
        for f0, f1 in pipe.sim.chunk_ranges(num_latent_frames):
            frames = f1 - f0
            planned.setdefault(frames * tokens_per_frame, 1)
            if f1 < num_latent_frames:
                planned[tokens_per_frame] = max(planned.get(tokens_per_frame, 1), frames)
    assert dict(pipe._rollout_spec(8, tokens_per_frame).causal_blocks) == planned


def test_window_must_fit_the_pool():
    pipe = _envelope_pipe(window_frames=8, pool_history=7)
    pipe.check_envelope(480, 832, 1801)  # a window slides; the length is free
    with pytest.raises(ValueError, match="window of 7 latent frames"):
        pipe.check_envelope(640, 640, 33)


def test_measuring_pool_holds_the_warmup_and_the_window():
    pipe = _envelope_pipe()  # full history, 4-frame chunks
    assert pipe._measuring_history(4) == 8  # 4 latent frames need 3; the floor is two chunks
    assert pipe._measuring_history(226) == 225
    windowed = _envelope_pipe(window_frames=64)
    assert windowed._measuring_history(4) == 63
    assert windowed._measuring_history(226) == 63  # a windowed rollout reads no more


@pytest.mark.parametrize("chunk_frames, lengths", [(1, [9]), (2, [13]), (4, [21, 9, 13])])
def test_warmup_lengths_reach_every_forward_a_rollout_runs(chunk_frames, lengths):
    """The warm rollouts run, between them, every forward a rollout of any length
    runs. With a first frame: that frame's clean pass, a full chunk's denoising steps
    and clean pass, and the denoising steps of every shorter last chunk. Without one,
    frame 0 is denoised too and every chunk carries null action rows."""
    pipe = _envelope_pipe()
    pipe.sim = sim_settings(dict(CHECKPOINT_BLOCK, chunk_size=chunk_frames))
    assert pipe.default_warmup_num_frames == lengths

    def forwards(num_pixel_frames, first_frame_given):
        """``(clean pass, chunk frames, null action rows)`` of every forward."""
        num_latent_frames = pipe._latent_frames(num_pixel_frames)
        kinds = set()
        for f0, f1 in pipe.sim.chunk_ranges(num_latent_frames):
            null_actions = f0 == 0 or not first_frame_given
            if f0 > 0 or not first_frame_given:  # a given first frame is not denoised
                kinds.add((False, f1 - f0, null_actions))
            if f1 < num_latent_frames:
                kinds.add((True, f1 - f0, null_actions))
        return kinds

    for given in (True, False):
        warmed = set().union(*(forwards(n, given) for n in lengths))
        served = set().union(*(forwards(4 * n + 1, given) for n in range(1, 3 * chunk_frames + 3)))
        assert warmed == served


def test_warmup_plan_keeps_every_default_length():
    """The first-frame sizes come from the serving config; the lengths that reach every
    forward are always warmed, whatever lengths the config adds or gets wrong."""
    pipe = _envelope_pipe()
    pipe.pipeline_config = SimpleNamespace(
        compilation=SimpleNamespace(resolutions=[(480, 832), (360, 640)], num_frames=[41, 1, 4])
    )
    shapes, steps = pipe.resolve_warmup_plan()
    assert shapes == [(h, w, f) for h, w in ((480, 832), (360, 640)) for f in (21, 9, 13, 41)]
    assert steps == 4, "the checkpoint's fixed schedule"
    # 4 pixel frames are one latent frame: the first frame and nothing generated.
    pipe.pipeline_config.compilation = SimpleNamespace(resolutions=None, num_frames=[1])
    shapes, _ = pipe.resolve_warmup_plan()
    assert shapes == [(640, 640, f) for f in (21, 9, 13)]
    # The executor compares this key with the warmed shapes; the rollout's frame size
    # is not known before the first frame is resolved, so the key says so.
    assert None in pipe.request_warmup_cache_key(SimpleNamespace())


def test_warmup_requests_are_served_requests(monkeypatch):
    """Warmup sends, per shape, what clients send, each with a prompt that fills the
    text cache. First forward dynamics: a first frame of the listed size and null
    action rows of the checkpoint's default embodiment, with size and length left to
    the request path. Then a request without a first frame and without actions, at the
    same size and length and with its prompt as given."""
    sent = []
    monkeypatch.setattr(Cosmos3SimPipeline, "forward", lambda self, **kwargs: sent.append(kwargs))
    pipe = _envelope_pipe()
    pipe.sim = sim_settings(CHECKPOINT_BLOCK)
    pipe._run_warmup(480, 832, 13, 4)
    with_actions, without_actions = sent
    for request in sent:
        assert len(request["prompt"].split()) == 512 and request["max_sequence_length"] == 512
        assert request["use_guardrails"] is False and "seed" not in request
    assert with_actions["prompt"] == without_actions["prompt"]

    assert with_actions["image"].size == (832, 480) and with_actions["image"].mode == "RGB"
    assert with_actions["action_mode"] == "forward_dynamics"
    assert with_actions["domain_name"] == "agibotworld"
    assert with_actions["action"].shape == (12, 59) and not with_actions["action"].any()
    assert with_actions["action_chunk_size"] == 12
    assert not {"height", "width", "num_frames"} & set(with_actions)

    assert not {"image", "action", "action_mode", "action_chunk_size"} & set(without_actions)
    size = (without_actions["height"], without_actions["width"], without_actions["num_frames"])
    assert size == (480, 832, 13)
    assert not {"use_duration_template", "use_resolution_template"} & set(without_actions)


def test_every_warmup_request_ends_with_the_rank_status_exchange(monkeypatch):
    """A rank's warmup request reports its outcome to the other ranks whether it failed
    or not: a rank whose request succeeded takes part too, so it stops with the rank
    that holds a failure instead of waiting for it at the next barrier."""
    exchanged = []
    exchange = pipeline_sim.synchronize_media_prepare_status

    def record(error):
        exchanged.append(error)
        exchange(error)

    monkeypatch.setattr(pipeline_sim, "synchronize_media_prepare_status", record)
    pipe = _envelope_pipe()
    pipe.sim = sim_settings(CHECKPOINT_BLOCK)

    monkeypatch.setattr(Cosmos3SimPipeline, "forward", lambda self, **kwargs: None)
    pipe._run_warmup(480, 832, 13, 4)
    assert exchanged == [None, None]  # one exchange per request of the shape

    failure = RuntimeError("chunk decode failed")
    exchanged.clear()

    def fail(self, **kwargs):
        raise failure

    monkeypatch.setattr(Cosmos3SimPipeline, "forward", fail)
    with pytest.raises(RuntimeError, match="chunk decode failed"):
        pipe._run_warmup(480, 832, 13, 4)
    assert exchanged == [failure]  # the shape's second request is not sent

    # A failure of the second request is exchanged as well.
    exchanged.clear()
    monkeypatch.setattr(
        Cosmos3SimPipeline,
        "forward",
        lambda self, **kwargs: fail(self) if "image" not in kwargs else None,
    )
    with pytest.raises(RuntimeError, match="chunk decode failed"):
        pipe._run_warmup(480, 832, 13, 4)
    assert exchanged == [None, failure]


def test_warmup_that_ran_shapes_ends_graph_capture(monkeypatch):
    """After a warmup that ran shapes the chunk forward captures no more graphs: a
    frame size warmup did not run is served without them, so the graphs do not grow
    with the frame sizes clients send. A warmup with no shape to run leaves capture
    open, as does a skipped one, which never calls ``warmup``: every frame size then
    captures its graphs on its first request."""
    pipe = _envelope_pipe(pool_history=8)
    pipe.pipeline_config = SimpleNamespace(torch_compile=SimpleNamespace(enable_autotune=False))
    runner = Mock(allow_capture=True)
    pipe._cuda_graph_runners = {"transformer.forward_causal": runner}
    passes = []
    monkeypatch.setattr(
        Cosmos3SimPipeline, "_run_warmup_pass", lambda self, shapes, steps: passes.append(shapes)
    )

    monkeypatch.setattr(Cosmos3SimPipeline, "resolve_warmup_plan", lambda self: ([], 4))
    pipe.warmup()
    assert passes == [] and runner.allow_capture is True

    shapes = [(480, 832, 13)]
    monkeypatch.setattr(Cosmos3SimPipeline, "resolve_warmup_plan", lambda self: (shapes, 4))
    pipe.warmup()
    assert passes == [shapes] and runner.allow_capture is False


def test_cache_keeps_state_only_for_the_specs_a_warmup_ran():
    """Once a warmup has run, graphs exist only over the specs it ran. Closing a
    rollout of any other spec frees what the cache kept for it, so that state does not
    grow with the frame sizes clients send; a warmed spec keeps its state, which its
    graphs read. Without a warmup any spec may have graphs, and all are kept."""
    pipe = _envelope_pipe(pool_history=8)
    warmed, other = pipe._rollout_spec(8, 394), pipe._rollout_spec(8, 404)
    cache = Mock()

    pipe._close_rollout(cache, other)
    assert cache.mock_calls == [call.close()]

    pipe._warmed_up_shapes, pipe._warmed_specs = {(480, 832, 13)}, {warmed}
    cache.reset_mock()
    pipe._close_rollout(cache, warmed)
    assert cache.mock_calls == [call.close()]
    cache.reset_mock()
    pipe._close_rollout(cache, other)
    assert cache.mock_calls == [call.close(), call.drop_spec_metadata(other)]


def test_warmup_sizes_the_pool_from_the_measured_peak(monkeypatch):
    """The warmup shapes run over a pool just large enough for them, first to compile
    and capture, then measured; the pool is sized from the memory the measured peak
    leaves, and the shapes run again over that pool, so the graphs that stay are
    captured over it. The allocator's cache is in the peak once. A later pass runs
    once over the same pool."""
    pipe = _sizing_pipe(fraction=0.5)
    graphs = Mock(allow_capture=True)
    pipe._cuda_graph_runners = {"transformer.forward_causal": graphs}
    runs = _stub_warm_request(monkeypatch, pool_bytes=2 * GIB)
    runs_at_reset = []
    # An 80 GiB GPU with 18 GiB in use after the measured pass: torch holds 12 GiB and
    # held 31 GiB at most; the other 6 GiB include the 2 GiB measuring pool.
    _fake_gpu_memory(
        monkeypatch,
        total=80 * GIB,
        free=62 * GIB,
        reserved=12 * GIB,
        reserved_peak=31 * GIB,
        resets=lambda: runs_at_reset.append(len(runs)),
    )
    shapes = [(480, 832, 21), (480, 832, 9)]
    pipe._is_warmup = True
    pipe._run_warmup_pass(shapes, 4)

    assert [shape for _, shape in runs] == shapes * 3
    assert runs_at_reset == [2], "the peak is reset between the first and the measured pass"
    measuring, serving = runs[0][0], runs[4][0]
    assert all(pool is measuring for pool, _ in runs[:4])
    # 6 latent frames need 5 frames of history; the measuring pool's floor is two chunks.
    assert measuring.pool_tokens == pipe.pool_tokens_for_history(8, 394)
    assert measuring.is_shut_down
    graphs.clear.assert_called_once_with()
    # The peak is 31 GiB of torch's plus 4 GiB that are neither torch's nor the
    # measuring pool: 45 GiB are left, and half of that in 256-byte tokens.
    assert serving.pool_tokens == 45 * GIB // 2 // 256
    assert pipe._pool_settled and pipe._pool_tokens == serving.pool_tokens
    assert pipe._kv_cache is serving and not serving.is_shut_down

    pipe._run_warmup_pass(shapes, 4)
    assert len(runs) == 8 and runs[-1][0] is serving
    graphs.clear.assert_called_once_with()

    # 4 GiB more in the allocator's cache at the end, same peak: the same pool.
    cached = _sizing_pipe(fraction=0.5)
    _fake_gpu_memory(
        monkeypatch, total=80 * GIB, free=58 * GIB, reserved=16 * GIB, reserved_peak=31 * GIB
    )
    cached._is_warmup = True
    cached._run_warmup_pass(shapes, 4)
    assert cached._pool_tokens == serving.pool_tokens


def test_shape_that_outgrows_the_measuring_pool_is_captured_again(monkeypatch):
    """A later warmup shape with a larger frame rebuilds the measuring pool, which
    drops the graphs captured before it. The shapes then run once more before the
    measured pass, so that pass replays every shape. A pass with graph capture
    disallowed is the autotuner's: it measures nothing and settles nothing."""
    _fake_gpu_memory(
        monkeypatch, total=80 * GIB, free=62 * GIB, reserved=12 * GIB, reserved_peak=31 * GIB
    )
    runs = _stub_warm_request(monkeypatch, pool_bytes=2 * GIB)
    pipe = _sizing_pipe(fraction=0.5)
    graphs = Mock(allow_capture=False)
    pipe._cuda_graph_runners = {"transformer.forward_causal": graphs}
    shapes = [(480, 832, 21), (640, 640, 21)]
    pipe._is_warmup = True

    pipe._run_warmup_pass(shapes, 4)
    assert len(runs) == 2 and not pipe._pool_settled
    assert pipe._pool_tokens == pipe.pool_tokens_for_history(8, 404)
    assert runs[0][0].is_shut_down and not runs[1][0].is_shut_down

    graphs.allow_capture = True
    pipe._kv_cache = None
    pipe._pool_tokens = None
    del runs[:]
    pipe._run_warmup_pass(shapes, 4)
    # two passes to capture (the second shape rebuilt the pool), one measured, one serving
    assert [shape for _, shape in runs] == shapes * 4
    assert pipe._pool_settled and runs[-1][0] is pipe._kv_cache


def test_warmup_needs_room_for_one_chunk_of_full_history(monkeypatch):
    """With full history the memory left after the warmup peak must hold one chunk of
    history; otherwise startup is refused, before the pass over the serving pool. A
    configured window is the user's and may be shorter than a chunk."""
    runs = _stub_warm_request(monkeypatch, pool_bytes=2 << 20)
    # The GPU is full at the peak: the pool gets half of the measuring pool's 2 MiB.
    _fake_gpu_memory(monkeypatch, total=80 * GIB, free=0, reserved=79 * GIB, reserved_peak=79 * GIB)
    pipe = _sizing_pipe()
    pipe._is_warmup = True
    with pytest.raises(RuntimeError, match="cannot hold one chunk of history"):
        pipe._run_warmup_pass([(480, 832, 21)], 4)
    assert len(runs) == 2 and runs[0][0].is_shut_down

    # Another process holds 40 GiB now that it did not hold at torch's 79 GiB peak: the
    # sum is above the device's 80 GiB, and the pool gets nothing, not a negative size.
    _fake_gpu_memory(monkeypatch, total=80 * GIB, free=0, reserved=40 * GIB, reserved_peak=79 * GIB)
    shared = _sizing_pipe()
    shared._is_warmup = True
    with pytest.raises(RuntimeError, match=r"leaves 0\.00 GiB for the K/V cache"):
        shared._run_warmup_pass([(480, 832, 21)], 4)
    assert shared._pool_tokens == 0 and len(runs) == 4

    _fake_gpu_memory(
        monkeypatch, total=80 * GIB, free=62 * GIB, reserved=12 * GIB, reserved_peak=31 * GIB
    )
    windowed = _sizing_pipe(window_frames=3)  # 2 frames of history, half a chunk
    windowed._is_warmup = True
    windowed._run_warmup_pass([(480, 832, 21)], 4)
    assert len(runs) == 7 and runs[-1][0] is windowed._kv_cache


def test_ranks_serve_from_the_smallest_pool(monkeypatch):
    """Each rank measures its own GPU; all of them serve from the smallest pool any of
    them measured, so they accept and refuse the same requests."""
    reductions = []

    def all_reduce(tensor, op):
        reductions.append(op)
        tensor.fill_(min(int(tensor.item()), 1000))  # the other rank measured 1000 tokens

    monkeypatch.setattr(pipeline_sim.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(pipeline_sim.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(pipeline_sim.dist, "all_reduce", all_reduce)
    pipe = _envelope_pipe()
    pipe._device = torch.device("cpu")
    pipe._settle_pool_tokens(1320)
    assert pipe._pool_tokens == 1000 and pipe._pool_settled
    pipe._settle_pool_tokens(640)
    assert pipe._pool_tokens == 640
    assert reductions == [pipeline_sim.dist.ReduceOp.MIN] * 2


def test_pool_sized_from_a_byte_budget_fits_it():
    """The pool sized from a byte budget is whole pages. What the cache maps for it
    exceeds the budget by less than one allocator chunk, at most 32 MiB, and one more
    page would not fit the budget."""
    pipe = _sizing_pipe()
    for budget in (100 * (1 << 20) + 1, 3 * GIB + 12345, 22 * GIB, 71 * GIB - 1):
        tokens = pipe._pool_tokens_for_bytes(budget)
        assert tokens > 0 and tokens % KV_TOKENS_PER_PAGE == 0
        assert pipe._pool_bytes_for_tokens(tokens) < budget + (32 << 20)
        assert pipe._pool_bytes_for_tokens(tokens + KV_TOKENS_PER_PAGE) > budget


def test_pool_built_without_warmup_takes_its_share_of_free_memory(monkeypatch):
    """Without warmup the pool is sized when a rollout first needs it, from the memory
    free then, and built once over the transformer's K/V geometry. An attention
    backend with no kernel for the page size gets no pool."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args, **kwargs: (40 * GIB, 80 * GIB))
    build = Mock(wraps=pipeline_sim.PagedRolloutKVCache, return_value=object())
    monkeypatch.setattr(pipeline_sim, "PagedRolloutKVCache", build)

    def pipe_on_backend(reads_pages):
        pipe = _sizing_pipe(fraction=0.5)
        cross_attention = pipe.transformer.gen_layers[0].cross_attention
        cross_attention.attn_backend = "VANILLA"
        cross_attention.attn = SimpleNamespace(
            head_dim=8, support_kv_cache_page_size=lambda tokens_per_page, dtype: reads_pages
        )
        return pipe

    pipe = pipe_on_backend(True)
    pool = pipe._kv_cache_manager()
    assert pool is build.return_value and pipe._kv_cache_manager() is pool
    assert pipe._pool_settled
    # half of the 40 GiB free, in 256-byte tokens
    build.assert_called_once_with(
        tokens_per_page=KV_TOKENS_PER_PAGE,
        pool_tokens=20 * GIB // 256,
        num_layers=2,
        num_kv_heads=4,
        head_dim=8,
        dtype=torch.bfloat16,
    )

    pipe = pipe_on_backend(False)
    with pytest.raises(RuntimeError, match="has no kernel for"):
        pipe._kv_cache_manager()
    assert pipe._kv_cache is None
    build.assert_called_once()


def test_domain_id_may_be_one_per_action_row():
    assert split_row_domain_ids(None) == (None, None)
    assert split_row_domain_ids(15) == (15, None)
    assert split_row_domain_ids([15, 15, 2, 2]) == (15, (15, 15, 2, 2))
    with pytest.raises(ValueError, match="must not be empty"):
        split_row_domain_ids([])


def test_request_is_checked_at_the_size_of_its_frames(monkeypatch):
    """A first frame smaller than its canvas is generated at its own size, with fewer
    tokens per frame, so more of its frames fit the cache than the canvas would
    suggest. The request check counts the frames the rollout generates."""
    on_canvas = _GenericRequest(num_frames=1201, action_chunk_size=1200)
    smaller = _GenericRequest(
        num_frames=1201,
        action_chunk_size=1200,
        action_content_height=360,
        action_content_width=640,
    )
    resolved = [on_canvas]
    monkeypatch.setattr(
        Cosmos3OmniMoTPipeline, "_resolve_request", lambda self, **kwargs: resolved[0]
    )
    pipe = _envelope_pipe(pool_history=225)  # 225 frames of the 832x480 canvas
    request = dict(action_mode="forward_dynamics", domain_name=None, domain_id=None)
    with pytest.raises(ValueError, match="full history"):
        pipe._resolve_sim_request(raw_action_dim=None, **request)
    resolved[0] = smaller
    assert pipe._resolve_sim_request(raw_action_dim=None, **request)[0] is smaller


def test_forward_dynamics_request_that_generates_no_frame_is_refused(monkeypatch):
    """Every latent frame after the first takes ``A`` action rows. A trajectory shorter
    than that would come back as the first frame alone, so it is refused."""
    resolved = [_GenericRequest(num_frames=4, action_chunk_size=3)]
    monkeypatch.setattr(
        Cosmos3OmniMoTPipeline, "_resolve_request", lambda self, **kwargs: resolved[0]
    )
    pipe = _envelope_pipe()
    request = dict(action_mode="forward_dynamics", domain_name=None, domain_id=None)
    with pytest.raises(ValueError, match="action_chunk_size=3 generates none"):
        pipe._resolve_sim_request(raw_action_dim=None, **request)
    resolved[0] = _GenericRequest(num_frames=5, action_chunk_size=4)
    assert pipe._resolve_sim_request(raw_action_dim=None, **request)[0] is resolved[0]


def test_domain_runs_group_consecutive_rows():
    """The embodiments of a request's action rows as stretches of consecutive rows:
    one projection per stretch. The null rows of frame 0 join the first stretch."""
    assert domain_runs((15, 15, 2, 2, 15), lead_rows=4) == [(6, 15), (2, 2), (1, 15)]
    cookbook = [15] * 300 + [2] * 300 + [15] * 300
    assert domain_runs(cookbook, lead_rows=4) == [(304, 15), (300, 2), (300, 15)]
    assert domain_runs([7]) == [(1, 7)]
    with pytest.raises(ValueError, match="no embodiment"):
        domain_runs([])


def test_domain_name_may_be_one_per_action_row():
    s = sim_settings(CHECKPOINT_BLOCK)
    assert s.row_domain_ids(["agibotworld", " ABC_Yam ", "camera_pose"]) == (15, 16, 2)
    with pytest.raises(ValueError, match="declares no domain id for embodiment 'droid_lerobot'"):
        s.row_domain_ids(["agibotworld", "droid_lerobot"])
    with pytest.raises(ValueError, match="must not be empty"):
        s.row_domain_ids([])


def test_domain_parameters_take_one_value_or_one_per_row():
    """The request's ``domain_id`` and ``domain_name`` pass validation as one value or
    as a list with one value per action row."""
    pipe = _envelope_pipe()
    pipe._resolver = bare_resolver("qwen3")
    specs = pipe.extra_param_specs

    def validate(**extra_params):
        validate_visual_gen_params(
            VisualGenParams(extra_params=extra_params),
            declared_defaults={},
            extra_param_specs=specs,
        )

    for domain_id in (15, [15, 15, 2, 2]):
        validate(domain_id=domain_id)
    for domain_id in ([], "15", 1.5, True, [15, "2"]):
        with pytest.raises(ValueError, match="domain_id must be an integer"):
            validate(domain_id=domain_id)
    for domain_name in ("agibotworld", ["agibotworld", "camera_pose"]):
        validate(domain_name=domain_name)
    for domain_name in ([], 15, ["agibotworld", 15]):
        with pytest.raises(ValueError, match="domain_name must be a string"):
            validate(domain_name=domain_name)


def test_output_takes_the_video_the_rollout_decoded(monkeypatch):
    """A video decoded during the rollout is returned as is, with the trajectory cut to
    the width the request sent; the latents are decoded only when it was not."""
    monkeypatch.setattr(Cosmos3SimPipeline, "rank", property(lambda self: 0))
    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.safety_checker = None
    video = torch.zeros(1, 5, 4, 4, 3, dtype=torch.uint8)
    inputs = SimpleNamespace(actions=torch.ones(1, 4, 8), raw_action_dim=3, latents=object())

    def output(video):
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        timer.mark_denoise_start()
        return pipe._rollout_output(
            SimpleNamespace(frame_rate=24.0),
            inputs,
            video,
            use_guardrails=False,
            pipeline_start=0.0,
            timer=timer,
        )

    pipe.decode_latents = Mock(side_effect=AssertionError("the latents were decoded again"))
    out = output(video)
    assert out.video is video and out.frame_rate == 24.0
    assert out.action.shape == (1, 4, 3) and out.action.dtype == torch.float32

    pipe.decode_latents = Mock(return_value=video)
    inputs.actions = None
    out = output(None)
    assert out.video is video and out.action is None
    assert pipe.decode_latents.call_args.args[0] is inputs.latents


def test_chunk_noise_seeds_wrap_at_64_bits(monkeypatch):
    """A chunk's noise is seeded with the request's seed plus the chunk's first frame,
    in unsigned 64-bit arithmetic: a seed at the top of the range wraps instead of
    failing at a later chunk, and an ordinary seed is the plain sum."""
    seeds = []

    def generator(seed, device):
        seeds.append(seed)
        return torch.Generator(device="cpu").manual_seed(seed)

    monkeypatch.setattr(pipeline_sim, "make_noise_generator", generator)
    pipe = _envelope_pipe()
    pipe._device = torch.device("cpu")
    top = torch.Generator().manual_seed(-1).initial_seed()
    assert top == 2**64 - 1
    for first_frame in (0, 1, 5):
        pipe._chunk_generator(top, first_frame)
        pipe._chunk_generator(42, first_frame)
    assert seeds == [2**64 - 1, 42, 0, 43, 4, 47]


def test_advertised_inputs_are_the_ones_the_rollout_takes():
    """What a caller discovers through ``extra_param_specs`` and ``ref_slot_specs`` is
    what a rollout runs: a prompt alone, or forward dynamics from a first frame. The
    family's other inputs are refused when the request is validated, before it is
    queued."""
    pipe = _envelope_pipe()
    pipe._resolver = bare_resolver("qwen3")
    specs, slots = pipe.extra_param_specs, pipe.ref_slot_specs
    family = Cosmos3OmniMoTPipeline.extra_param_specs.fget(pipe)

    assert set(specs) == set(SIM_EXTRA_PARAMS) and set(specs) < set(family)
    assert set(slots) == {"image_reference"}
    assert [role.role for role in slots["image_reference"].roles] == ["first_frame"]
    # An action request is still answered with a tensor payload, and a request that
    # sets no mode is the prompt-only rollout.
    assert specs["action_mode"].requires_tensor_output is True
    assert specs["action_mode"].default is None
    # The action inputs describe the Sim request, not the family's policy modes.
    for key in ("action", "raw_action_dim", "action_chunk_size"):
        description = specs[key].description
        assert description != family[key].description
        assert "policy" not in description and "inverse" not in description, key
    assert "normalized" in specs["action"].description

    def validate(**fields):
        validate_visual_gen_params(
            VisualGenParams(**fields),
            declared_defaults=None,
            extra_param_specs=specs,
            ref_slot_specs=slots,
        )

    first_frame = [MediaRef(content="frame.png", format="path")]
    validate()
    validate(extra_params={"enable_audio": False, "output_type": "video"})
    validate(
        image_reference=first_frame,
        extra_params={"action_mode": "forward_dynamics", "action": [[0.0] * 59] * 4},
    )

    for action_mode in ("policy", "inverse_dynamics"):
        with pytest.raises(ValueError, match=r"expected one of \['forward_dynamics'\]"):
            validate(image_reference=first_frame, extra_params={"action_mode": action_mode})
    with pytest.raises(ValueError, match="'video_reference' is not accepted"):
        validate(video_reference=[MediaRef(content="clip.mp4", format="path")])
    with pytest.raises(ValueError, match="does not generate audio"):
        validate(extra_params={"enable_audio": True})
    with pytest.raises(ValueError, match=r"expected one of \['video'\]"):
        validate(extra_params={"output_type": "image"})
    refused = {
        "edge": True,
        "show_input": True,
        "condition_video_latent_indexes": [0, 1],
        "use_state": True,
        "view_point": "ego_view",
        "sigma_grid": "native",
        "flow_shift": 3.0,
    }
    assert set(refused) < set(family)
    for key, value in refused.items():
        with pytest.raises(ValueError, match=rf"Unknown extra_params \['{key}'\]"):
            validate(extra_params={key: value})


@dataclass(frozen=True)
class _GenericRequest:
    """The fields of the generic request resolution's result that the Sim pipeline reads."""

    height: int = 480
    width: int = 832
    num_frames: int = 17
    action_chunk_size: Optional[int] = 4
    action_content_height: Optional[int] = None
    action_content_width: Optional[int] = None


def test_request_resolves_the_embodiment_of_each_action_row(monkeypatch):
    """Per-row names become per-row ids. The generic resolution gets the first row's
    embodiment, completed from the checkpoint's table; one value per action row is
    required, in one of the two parameters."""
    seen = {}

    def generic_resolution(self, **kwargs):
        seen.update(kwargs)
        return _GenericRequest()

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_resolve_request", generic_resolution)
    pipe = _envelope_pipe()
    pipe.sim = sim_settings(CHECKPOINT_BLOCK)

    def resolve(domain_name, domain_id):
        """The embodiment id of each action row, as the request resolution returns it."""
        return pipe._resolve_sim_request(
            action_mode="forward_dynamics",
            domain_name=domain_name,
            domain_id=domain_id,
            raw_action_dim=None,
        )[1]

    names = ["agibotworld", "agibotworld", "abc_yam", "abc_yam"]
    assert resolve(names, None) == (15, 15, 16, 16)
    assert (seen["domain_name"], seen["domain_id"], seen["raw_action_dim"]) == (
        "agibotworld",
        15,
        59,
    )
    assert resolve(None, [15, 15, 16, 16]) == (15, 15, 16, 16)
    assert resolve("abc_yam", None) is None
    # A list in either field leaves the other one unset, whatever the order or the values.
    for name_and_id in (
        (names, [15, 15, 16, 16]),
        (names, 16),
        (names, 15),
        ("agibotworld", [15, 15, 16, 16]),
    ):
        with pytest.raises(ValueError, match="domain_name or as domain_id, not both"):
            resolve(*name_and_id)
    with pytest.raises(ValueError, match="got 2 domain ids for 4 action rows"):
        resolve(names[:2], None)
    # Every row's id must name one of the model's projections, checked before any input
    # is decoded.
    pipe.transformer.num_embodiment_domains = 20
    with pytest.raises(ValueError, match=r"domain_id must be in \[0, 20\), got \[999\]"):
        resolve(None, [15, 15, 999, 15])
    del pipe.transformer.num_embodiment_domains
    # Rows of one request share the action width.
    pipe.sim = sim_settings(dict(CHECKPOINT_BLOCK, conditioning=CONDITIONING_SCHEMA_3))
    with pytest.raises(ValueError, match="contradicts the checkpoint"):
        resolve(["agibotworld", "agibotworld", "camera_pose", "camera_pose"], None)


def test_request_without_actions_takes_an_embodiment(monkeypatch):
    """A request with a prompt alone has an embodiment too: the one it names, else the
    checkpoint's default. Its null action rows are projected with that embodiment's
    weights, so its id reaches the rollout."""
    seen = {}

    def generic_resolution(self, **kwargs):
        seen.update(kwargs)
        return _GenericRequest()

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_resolve_request", generic_resolution)
    pipe = _envelope_pipe()

    def resolve(domain_name=None, domain_id=None):
        pipe._resolve_sim_request(
            action_mode=None, domain_name=domain_name, domain_id=domain_id, raw_action_dim=None
        )
        return seen["domain_name"], seen["domain_id"], seen["raw_action_dim"]

    assert resolve() == ("agibotworld", 15, None)
    assert resolve(domain_name="abc_yam") == ("abc_yam", 16, None)
    assert resolve(domain_id=2) == ("camera_pose", 2, None)
    # An embodiment per action row needs action rows: without them it would silently
    # become the first row's embodiment.
    for per_row in ({"domain_name": ["agibotworld", "abc_yam"]}, {"domain_id": [15, 16]}):
        with pytest.raises(ValueError, match="per action row only with an action trajectory"):
            resolve(**per_row)
    # An id the checkpoint does not list passes when the model has a projection for it.
    pipe.transformer.num_embodiment_domains = 20
    assert resolve(domain_id=7) == (None, 7, None)
    with pytest.raises(ValueError, match=r"domain_id must be in \[0, 20\), got \[25\]"):
        resolve(domain_id=25)

    # The null action rows are projected with the embodiment this test checks, and the
    # latents have the size the request resolved: 9 frames of 64x64 pixels.
    pipe._device = torch.device("cpu")
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipe.transformer.latent_channel_size = 16
    monkeypatch.setattr(Cosmos3SimPipeline, "_keeps_rollout_latents", lambda self: False)
    pipe._sim_action_hidden = lambda given, domain_id, row_ids, frames: (given, domain_id, frames)
    request = SimpleNamespace(
        do_action=False,
        domain_name="abc_yam",
        domain_id=16,
        raw_action_dim=None,
        num_frames=9,
        height=64,
        width=64,
    )
    inputs = pipe._prepare_rollout(request, None, None, seed=0)
    assert inputs.action_hidden == (None, 16, 3)
    assert inputs.latent_shape == (16, 3, 4, 4)
    assert inputs.first_frame is None and inputs.actions is None and inputs.latents is None
    # Action rows without forward dynamics would not be used: refused, not dropped.
    with pytest.raises(ValueError, match="action rows without an action mode"):
        pipe._prepare_rollout(request, None, [[0.0] * 59] * 4, seed=0)


def test_requests_the_rollout_does_not_run_are_refused(monkeypatch):
    """A prompt alone and forward dynamics reach the generic resolution. The other
    action modes, transfer controls, a reference video, audio, image output and a first
    frame without an action trajectory are refused before it."""
    resolved_modes = []

    def generic_resolution(self, **kwargs):
        resolved_modes.append(kwargs["action_mode"])
        return _GenericRequest()

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_resolve_request", generic_resolution)
    pipe = _envelope_pipe()

    def resolve(action_mode=None, **inputs):
        return pipe._resolve_sim_request(
            action_mode=action_mode, domain_name=None, domain_id=None, raw_action_dim=None, **inputs
        )

    for action_mode in ("policy", "inverse_dynamics"):
        with pytest.raises(ValueError, match="runs action_mode='forward_dynamics' only"):
            resolve(action_mode, image=object())
    with pytest.raises(ValueError, match="takes no transfer controls and no reference video"):
        resolve(transfer_config=object())
    with pytest.raises(ValueError, match="takes no transfer controls and no reference video"):
        resolve("forward_dynamics", image=object(), video=b"clip")
    with pytest.raises(ValueError, match="first frame together with an action trajectory"):
        resolve(image=object())
    with pytest.raises(ValueError, match="does not generate audio"):
        resolve(enable_audio=True)
    with pytest.raises(ValueError, match="generates video only"):
        resolve(output_type="image")
    assert resolved_modes == []

    resolve()
    resolve(output_type="video")
    resolve("forward_dynamics", image=object())
    assert resolved_modes == [None, None, "forward_dynamics"]


def test_request_runs_through_the_sim_entry_point(monkeypatch):
    """``forward`` takes the family's arguments, hands the family's request resolution
    every argument it takes, and runs a request in this order: resolution, the prompt's
    tokens, the text guardrail, the inputs, the rollout, the output. A prompt the text
    cache cannot hold stops the request before the guardrail and before any input is
    decoded; a blocked prompt returns an empty output."""
    family = inspect.signature(Cosmos3OmniMoTPipeline.forward).parameters
    assert list(inspect.signature(Cosmos3SimPipeline.forward).parameters) == list(family)
    resolved_by_family = set(
        inspect.signature(Cosmos3OmniMoTPipeline._resolve_request).parameters
    ) - {"self"}

    monkeypatch.setattr(pipeline_sim.pipeline_cosmos3, "TRTLLM_DISABLE_COSMOS3_GUARDRAILS", False)
    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
    torch.nn.Module.__init__(pipe)
    calls = []
    blocked, too_long = [False], [False]

    def step(name, result=None):
        def record(*args, **kwargs):
            calls.append((name, args, kwargs))
            if name == "tokens" and too_long[0]:
                raise ValueError("prompt exceeds the checkpoint's text cache")
            return blocked[0] if name == "guardrail" else result

        return record

    pipe._resolve_sim_request = step("resolution", ("request", (15, 16)))
    pipe._prompt_ids = step("tokens", "ids")
    pipe._is_text_blocked = step("guardrail")
    pipe._prepare_rollout = step("inputs", "inputs")
    pipe._rollout = step("rollout", "video")
    pipe._rollout_output = step("output", "result")

    def run(prompt="a prompt"):
        calls.clear()
        return pipe.forward(
            prompt,
            negative_prompt="a negative prompt",
            image="first frame",
            seed=7,
            action="rows",
            action_mode="forward_dynamics",
            use_duration_template=False,
        )

    assert run() == "result"
    assert [name for name, _, _ in calls] == [
        "resolution",
        "tokens",
        "guardrail",
        "inputs",
        "rollout",
        "output",
    ]
    by_name = {name: (args, kwargs) for name, args, kwargs in calls}
    fields = by_name["resolution"][1]
    assert set(fields) == resolved_by_family
    assert fields["image"] == "first frame" and fields["action_mode"] == "forward_dynamics"
    assert fields["use_duration_template"] is False
    assert fields["use_resolution_template"] is None
    assert by_name["tokens"] == (("request", ["a prompt"]), {})
    assert by_name["guardrail"][0] == (["a prompt"], "a negative prompt", True)
    assert by_name["inputs"][0] == ("request", (15, 16), "rows", 7)
    assert by_name["rollout"][0] == ("request", "inputs")
    assert by_name["rollout"][1]["cond_ids"] == "ids" and by_name["rollout"][1]["seed"] == 7
    assert by_name["output"][0] == ("request", "inputs", "video")
    assert by_name["output"][1]["use_guardrails"] is True

    too_long[0] = True
    with pytest.raises(ValueError, match="exceeds the checkpoint's text cache"):
        run()
    assert [name for name, _, _ in calls] == ["resolution", "tokens"]
    too_long[0] = False

    blocked[0] = True
    out = run()
    assert out.video is None and out.action is None
    assert [name for name, _, _ in calls] == ["resolution", "tokens", "guardrail"]

    with pytest.raises(ValueError, match="one prompt per request"):
        run(["one", "two"])


def test_full_history_that_does_not_fit_is_refused_before_the_cache_opens():
    """Served without warmup, the pool size is first known when the rollout starts: a
    full-history request it cannot hold is refused there, before the cache opens and the
    prompt tower runs."""
    pipe = _envelope_pipe(window_frames=None, pool_history=8)
    cache = Mock()
    pipe._kv_cache = cache
    pipe.transformer.write_prompt_kv = Mock()
    pipe.offloader = SimpleNamespace(context_if_requested=None)
    pipe._steps = FixedStochasticSchedule((), (), ())
    inputs = SimpleNamespace(latent_shape=(16, 20, 30, 52), first_frame=None, actions=None)
    with pytest.raises(ValueError, match="runs full history"):
        pipe._rollout_begin(
            SimpleNamespace(schedule=SimpleNamespace(grid="fixed")),
            inputs,
            cond_ids=SimpleNamespace(shape=(1, 16)),
            seed=0,
        )
    cache.open.assert_not_called()
    pipe.transformer.write_prompt_kv.assert_not_called()


def test_rollout_pins_the_prompt():
    """A prompt that fills the text cache is pinned whole. Which frames the request
    gives and how long the prompt is are decided without reading a tensor from the
    device."""
    pipe = _envelope_pipe(pool_history=8)
    cache = Mock()
    pipe._kv_cache = cache
    pipe.transformer.write_prompt_kv = Mock()
    pipe.offloader = SimpleNamespace(context_if_requested=None)
    pipe._steps = FixedStochasticSchedule((), (), ())
    inputs = SimpleNamespace(latent_shape=(16, 6, 30, 52), first_frame=None, actions=None)

    def begin(prompt_tokens, **request):
        return pipe._rollout_begin(
            SimpleNamespace(schedule=SimpleNamespace(grid="fixed"), **request),
            inputs,
            # The length is the tensor's: a stand-in no tensor read accepts.
            cond_ids=SimpleNamespace(shape=(1, prompt_tokens)),
            seed=0,
        )

    rollout = begin(512)
    assert rollout.text_len == 512 and rollout.first_frame is None
    assert rollout.null_actions, "no action stream: every frame's action rows are null"
    assert cache.open.call_args.kwargs == {"pin_tokens": 512}
    spec = pipe._rollout_spec(pipe._history_frames_for(394), 394)
    assert cache.open.call_args.args == (rollout.spec,) == (spec,)
    # the prompt's length, and the positions the tower runs over: the whole text cache
    assert pipe.transformer.write_prompt_kv.call_args.args[2:] == (512, 512)
    cache.commit.assert_called_once_with(512)

    # Only a rollout warmup runs over the pool that serves marks its spec as warmed.
    assert pipe._warmed_specs == set()
    pipe._is_warmup = True
    begin(512)
    pipe._is_warmup = False
    assert pipe._warmed_specs == {rollout.spec}

    # A first-frame request: the frame and the action rows are stand-ins no tensor
    # operation accepts, so reading either would fail.
    inputs.first_frame = inputs.actions = object()
    rollout = begin(16, action_mode="forward_dynamics", num_frames=21)
    assert rollout.first_frame is inputs.first_frame and not rollout.null_actions
    assert pipe.transformer.write_prompt_kv.call_args.args[2:] == (16, 512)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fixed_schedule_steps_as_the_scheduler_does(dtype):
    """The rollout's own step against ``FlowMatchEulerDiscreteScheduler.step``, bit for
    bit: the same levels, the same clean estimate, the same noise from the same
    stream. The last step lands on level 0, where the scheduler multiplies its noise
    by zero and the rollout draws none. The sample handed in is left alone."""
    t_list = CHECKPOINT_BLOCK["fixed_step_sampler_config"]["t_list"]

    def scheduler():
        return FlowMatchEulerDiscreteScheduler.from_config(
            {"num_train_timesteps": 1000, "shift": 1.0, "stochastic_sampling": True}
        )

    policy = Cosmos3SamplingPolicy(fixed_sigmas=tuple(t_list))
    fixed = SamplingSchedule(grid="fixed", flow_shift=1.0)
    steps = policy.fixed_stochastic_schedule(scheduler(), "cpu", fixed)
    reference = scheduler()
    policy.set_timesteps(reference, len(t_list), device="cpu", schedule=fixed)
    assert len(steps) == len(t_list)
    assert [mix is None for mix in steps.mixes] == [False] * (len(t_list) - 1) + [True]

    torch.manual_seed(0)
    x = torch.randn(1, 4, 2, 6, 6).to(dtype)
    x_ref = x.clone()
    ours, theirs = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for i, t in enumerate(reference.timesteps):
        velocity = torch.randn(x.shape).to(dtype)
        assert torch.equal(steps.timesteps[i], t.reshape(1))
        before = x.clone()
        stepped = steps.step(i, velocity, x, ours)
        assert torch.equal(x, before)
        x_ref = reference.step(velocity, t, x_ref, generator=theirs, return_dict=False)[0]
        assert stepped.dtype == dtype and torch.equal(stepped, x_ref), f"step {i}"
        x = stepped

    with pytest.raises(RuntimeError, match="distilled"):
        Cosmos3SamplingPolicy().fixed_stochastic_schedule(scheduler(), "cpu", fixed)


def test_prompt_is_tokenized_without_padding(monkeypatch):
    """The Sim pipeline hands the rollout the prompt's tokens and nothing else: the
    tensor's length is the prompt's length, which is how the rollout knows it without
    reading the device. The model has no negative prompt, so none is tokenized, and no
    mask is built. A prompt longer than the checkpoint's text cache is refused here."""
    tokenized = []
    tokens = [5, 6, 7, 151645]

    def token_ids(self, text, *args):
        tokenized.append(text)
        return tokens

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_prompt_token_ids", token_ids)
    pipe = _envelope_pipe()
    pipe._device = torch.device("cpu")
    request = SimpleNamespace(
        do_action=True, is_t2i=False, max_sequence_length=4096, use_system_prompt=False
    )

    def tokenize():
        return pipe._prompt_ids(request, ["a prompt"])

    ids = tokenize()
    assert ids.tolist() == [[5, 6, 7, 151645]] and ids.dtype == torch.long
    assert tokenized == ["a prompt"]

    tokens = [5] * 512
    assert tokenize().shape == (1, 512)
    tokens = [5] * 513
    with pytest.raises(
        ValueError, match="prompt of 513 tokens exceeds the checkpoint's text cache of 512"
    ):
        tokenize()


@pytest.mark.parametrize("sentences", [False, True])
def test_prompt_takes_the_sentences_the_request_resolved(monkeypatch, sentences):
    """A request without an action stream is tokenized with its prompt as given when
    its resolved request has both metadata sentences off, which is what the Sim's row
    of the defaults gives an unset request, and with both appended when they are on."""
    tokenized = []

    def token_ids(self, text, *args):
        tokenized.append(text)
        return [5, 6, 151645]

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_prompt_token_ids", token_ids)
    pipe = _envelope_pipe()
    pipe._device = torch.device("cpu")
    request = SimpleNamespace(
        do_action=False,
        is_t2i=False,
        height=480,
        width=832,
        num_frames=13,
        frame_rate=24.0,
        max_sequence_length=4096,
        use_system_prompt=False,
        use_duration_template=sentences,
        use_resolution_template=sentences,
    )
    pipe._prompt_ids(request, ["a prompt"])
    (text,) = tokenized
    assert (text == "a prompt") is not sentences
    assert text.startswith("a prompt")
    assert ("resolution" in text and "seconds long" in text) is sentences


def test_first_frame_is_encoded_alone(monkeypatch):
    """A request's first frame goes to the VAE as a clip of one frame, not repeated to
    the request's length. The rollout gets that frame's latent cut to the picture's
    content, the shape of the request's latents and its action rows. Storage for the
    latents exists only on a rank that decodes after the rollout."""
    monkeypatch.setattr(
        Cosmos3OmniMoTPipeline,
        "_preprocess_action_first_frame",
        lambda self, image, video, target_h, target_w: torch.zeros(1, 3, target_h, target_w),
    )
    encoded = []

    def encode(self, video_tensor):
        encoded.append(tuple(video_tensor.shape))
        frames = video_tensor.shape[2]
        return torch.ones(1, 16, frames, video_tensor.shape[3] // 16, video_tensor.shape[4] // 16)

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "_encode_video_tensor", encode)
    pipe = _envelope_pipe()
    pipe._device = torch.device("cpu")
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipe.transformer.latent_channel_size = 16
    rows = torch.zeros(1, 900, 64)
    pipe._prepare_action_latents = lambda **kwargs: (rows, None, None, 59)
    projected = []
    pipe._sim_action_hidden = lambda *args: projected.append(args) or "action tokens"

    keeps = [False]
    monkeypatch.setattr(Cosmos3SimPipeline, "_keeps_rollout_latents", lambda self: keeps[0])
    request = SimpleNamespace(
        do_action=True,
        action_mode="forward_dynamics",
        image=object(),
        height=480,
        width=832,
        num_frames=901,
        action_content_height=468,
        action_content_width=832,
        action_chunk_size=900,
        raw_action_dim=None,
        use_state=False,
        domain_id=15,
        domain_name=None,
    )
    row_ids = (15,) * 900

    inputs = pipe._prepare_rollout(request, row_ids, object(), seed=3)
    assert encoded == [(1, 3, 1, 480, 832)]
    assert inputs.first_frame.shape == (1, 16, 1, 29, 52) and bool((inputs.first_frame == 1).all())
    assert inputs.latent_shape == (16, 226, 29, 52)
    assert inputs.actions is rows and inputs.raw_action_dim == 59
    assert inputs.action_hidden == "action tokens" and projected == [(rows, 15, row_ids, 226)]
    # A rank that decodes the chunks as they finish, or decodes nothing, stores no latents.
    assert inputs.latents is None
    # A rank that decodes after the rollout gets storage for every frame.
    keeps[0] = True
    assert pipe._prepare_rollout(request, row_ids, object(), seed=3).latents.shape == (
        1,
        16,
        226,
        29,
        52,
    )

    monkeypatch.setattr(
        Cosmos3OmniMoTPipeline,
        "_encode_video_tensor",
        lambda self, video_tensor: torch.ones(1, 16, 2, 30, 52),
    )
    with pytest.raises(ValueError, match="first-frame latent has 2 frames"):
        pipe._prepare_rollout(request, row_ids, object(), seed=3)


@pytest.mark.parametrize(
    "rank, parallel_vae, streaming_vae, offloaded, keeps",
    [
        (0, False, True, False, False),  # rank 0 decodes the chunks as they finish
        (0, False, True, True, True),  # the VAE is an offload stage: decoded afterwards
        (0, False, False, False, True),  # no chunk decoder: decoded afterwards
        (0, True, True, False, True),  # parallel VAE decodes afterwards, on its ranks
        (1, True, True, False, True),
        (2, True, True, False, False),  # not a parallel-VAE rank: decodes nothing
        (1, False, True, False, False),  # a rank that decodes nothing
        (1, False, True, True, False),
    ],
)
def test_only_a_rank_that_decodes_afterwards_keeps_the_rollout_latents(
    monkeypatch, rank, parallel_vae, streaming_vae, offloaded, keeps
):
    monkeypatch.setattr(Cosmos3SimPipeline, "rank", property(lambda self: rank))
    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
    pipe._parallel_vae_enabled = parallel_vae
    pipe.pipeline_config = SimpleNamespace(visual_gen_mapping=SimpleNamespace(vae_ranks=[0, 1]))
    pipe.vae = SimpleNamespace(decode_stream_step=None) if streaming_vae else SimpleNamespace()
    pipe.offloader = SimpleNamespace(stages=lambda: ["vae"] if offloaded else [])
    assert pipe._keeps_rollout_latents() is keeps


def test_sim_vae_takes_the_latents_as_the_model_writes_them(monkeypatch):
    """A VAE loaded on a GPU gets the checkpoint's latent statistics folded in, and the
    pipeline then hands it latents untouched. A VAE loaded on the CPU is an offload
    stage, moved for every decode: it stays unfolded and the pipeline undoes the
    statistics. A GPU load waits for the folded weights once, so a decode stream of
    another GPU cannot read them early."""
    mean, std = [0.5, -1.0, 2.0], [1.0, 2.0, 0.5]
    loaded_with = []
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)

    def load(checkpoint_dir, device, dtype, options=None):
        loaded_with.append(options)
        vae = SimpleNamespace(
            config=SimpleNamespace(latents_mean=mean, latents_std=std),
            dtype=dtype,
            latent_affine_folded=False,
        )

        def fold(latents_mean, latents_std):
            assert latents_mean.tolist() == mean and latents_std.tolist() == std
            vae.latent_affine_folded = True

        vae.fold_latent_affine = fold
        return vae

    monkeypatch.setattr(pipeline_sim, "load_wino_vae", load)
    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
    torch.nn.Module.__init__(pipe)
    pipe._device = torch.device("cpu")
    pipe._decode_device = None
    pipe.offloader = SimpleNamespace(requested_components=lambda: [])
    pipe.pipeline_config = SimpleNamespace(parallel=SimpleNamespace(parallel_vae_size=1))
    latents = torch.randn(1, 3, 2, 4, 4).to(torch.bfloat16)

    pipe.vae = pipe._load_vae("checkpoint", torch.device("cuda:0"))
    # Every Sim VAE keeps cuDNN's heuristics, so every process encodes a first frame to
    # the same latent. The VAE that decodes chunks next to the K/V cache keeps one chunk
    # of frames per conv; with a decode GPU the rollout's VAE decodes nothing and keeps
    # its own depth.
    assert loaded_with == [{"conv_autotuning": False, "frame_buffer_chunks": 1}]
    pipe._decode_device = torch.device("cuda:1")
    pipe._load_vae("checkpoint", torch.device("cuda:1"))
    assert loaded_with[-1] == {"conv_autotuning": False}
    assert synchronized == [torch.device("cuda:0"), torch.device("cuda:1")]
    pipe._decode_device = None
    assert pipe.vae.latent_affine_folded
    assert pipe._scale_latents_for_decode(latents) is latents

    pipe.vae = pipe._load_vae("checkpoint", torch.device("cpu"))
    assert not pipe.vae.latent_affine_folded
    assert len(synchronized) == 2, "a VAE loaded on the CPU has nothing to wait for"
    std_bf16, mean_bf16 = (
        torch.tensor(values).view(1, 3, 1, 1, 1).to(torch.bfloat16) for values in (std, mean)
    )
    assert torch.equal(pipe._scale_latents_for_decode(latents), latents * std_bf16 + mean_bf16)


def test_decode_gpu_needs_the_chunks_decoded_during_the_rollout():
    """Component offloading and parallel VAE decode leave the decode until after the
    rollout. A decode GPU would then sit unused, so the serving config that asks for
    both is refused at load, by every rank."""

    def pipe_with(decode_device, offloaded=(), parallel_vae_size=1):
        pipe = _envelope_pipe()
        pipe._decode_device = decode_device
        pipe.offloader = SimpleNamespace(requested_components=lambda: list(offloaded))
        pipe.pipeline_config = SimpleNamespace(
            parallel=SimpleNamespace(parallel_vae_size=parallel_vae_size)
        )
        return pipe

    gpu1 = torch.device("cuda:1")
    pipe_with(gpu1)._check_decode_device()
    pipe_with(None, offloaded=["vae"], parallel_vae_size=2)._check_decode_device()
    for conflict in (dict(offloaded=["vae"]), dict(parallel_vae_size=2)):
        with pytest.raises(ValueError, match="needs the chunks decoded during the rollout"):
            pipe_with(gpu1, **conflict)._check_decode_device()


def _chunk_pipe():
    """A pipeline with what ``_rollout_chunk`` reads: a transformer that returns ones,
    the profiler off, and a request's work log."""
    pipe = Cosmos3SimPipeline.__new__(Cosmos3SimPipeline)
    pipe._device = torch.device("cpu")
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipe._profiler = SimpleNamespace(enabled=False)
    pipe._is_warmup = False
    pipe.denoise_progress = []
    # Read through the real ``_tf`` property.
    pipe.transformer = Mock()
    pipe.transformer.forward_causal.side_effect = lambda x, t, **kw: SimpleNamespace(
        video=torch.ones_like(x)
    )
    return pipe


@pytest.mark.parametrize("commit", [False, True], ids=["last", "committed"])
def test_rollout_chunk_records_each_generated_chunk_once(commit):
    """A generated chunk records one loop of the whole schedule; its clean pass is not a
    step. A first frame the request gives records nothing."""
    pipe = _chunk_pipe()
    steps = SimpleNamespace(
        timesteps=torch.tensor([900.0, 500.0, 100.0]), step=lambda i, v, x, g: x + v
    )
    ro = SimpleNamespace(
        kv_cache=Mock(),
        request=SimpleNamespace(frame_rate=24.0, action_fps=24.0),
        steps=steps,
        text_len=3,
        null_actions=False,
        offload=None,
        first_frame=None,
        latent_shape=(2, 2, 2),
        seed=0,
    )
    action = torch.zeros(1, 4, 8)

    x = pipe._rollout_chunk(ro, 1, 3, action, commit=commit)
    assert x.shape == (1, 2, 2, 2, 2)
    assert pipe.denoise_progress == [[3, 3]]
    assert pipe._tf.forward_causal.call_count == 3 + commit
    assert ro.kv_cache.commit.call_count == commit

    pipe.denoise_progress.clear()
    pipe._tf.forward_causal.reset_mock()
    ro.first_frame = torch.zeros(1, 2, 1, 2, 2)
    assert pipe._rollout_chunk(ro, 0, 1, action, commit=commit) is ro.first_frame
    assert pipe.denoise_progress == []
    assert pipe._tf.forward_causal.call_count == commit


def test_deco_basis_cache_exists_when_parent_wraps_graphs(monkeypatch, deco_recipe):
    """The parent installs the graph keys before returning to the Sim constructor."""
    from tensorrt_llm._torch.visual_gen.attention.backends.deco_basis import DenoiseBasis

    def setup(self, config):
        torch.nn.Module.__init__(self)
        self.pipeline_config = config
        self.offloader = SimpleNamespace(stages=lambda: [])
        self.transformer = SimpleNamespace(_forward_causal_core=lambda: None)
        self._cuda_graph_runners = {}
        self._setup_cuda_graphs()

    monkeypatch.setattr(Cosmos3OmniMoTPipeline, "__init__", setup)
    monkeypatch.setattr(Cosmos3SimPipeline, "_check_attention_backend", lambda self: None)
    monkeypatch.setattr(Cosmos3SimPipeline, "_check_decode_device", lambda self: None)
    recipe = deco_recipe(qk_smoothing=False)
    transformer = SimpleNamespace(
        quant_config=None,
        force_dynamic_quantization=False,
        dynamic_weight_quant=False,
        attention=SimpleNamespace(quant_attention_config=recipe, sparse_attention_config=None),
    )
    config = SimpleNamespace(
        model_configs={"transformer": transformer},
        extra_attrs={"deco_reuse_basis": True},
        cuda_graph=SimpleNamespace(enable=True),
    )
    pipe = Cosmos3SimPipeline(config)
    cache = pipe._deco_basis
    assert isinstance(cache, DenoiseBasis)
    runner = pipe._cuda_graph_runners["transformer.forward_causal"]
    keys = []
    for step in range(4):
        with cache.step(step):
            keys.append(runner.get_graph_key())
    assert keys[0] != keys[1] == keys[2] == keys[3]
    assert "basis_refresh" not in dict(runner.get_graph_key(clean_pass=True))

    config.extra_attrs["deco_reuse_basis"] = 1
    with pytest.raises(ValueError, match="boolean"):
        Cosmos3SimPipeline(config)
    config.extra_attrs["deco_reuse_basis"] = True
    transformer.attention.quant_attention_config = None
    with pytest.raises(ValueError, match="requires DeCo"):
        Cosmos3SimPipeline(config)
    transformer.attention.quant_attention_config = deco_recipe()
    with pytest.raises(ValueError, match="qk_smoothing"):
        Cosmos3SimPipeline(config)
    transformer.attention.quant_attention_config = deco_recipe(
        q_channels=0, k_channels=0, qk_smoothing=False
    )
    with pytest.raises(ValueError, match="compensation"):
        Cosmos3SimPipeline(config)
