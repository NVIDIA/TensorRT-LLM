# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from PIL import Image
from safetensors.torch import load_file

# Importing models applies every family's pipeline registration.
from tensorrt_llm._torch.visual_gen import models  # noqa: F401
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.preview.pipeline import (
    Magi2PreviewPipeline,
    _fit_image,
    _scheduler,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import AutoPipeline
from tensorrt_llm._torch.visual_gen.utils import classify_worker_error
from tensorrt_llm.visual_gen.args import VisualGenArgs

pytestmark = pytest.mark.cpu_only


def _checkpoint(path, *names) -> str:
    (path / "preview").mkdir()
    index = {"weight_map": {name: "model.safetensors" for name in names}}
    (path / "preview/model.safetensors.index.json").write_text(json.dumps(index))
    return str(path)


@pytest.fixture
def checkpoint(tmp_path) -> str:
    return _checkpoint(
        tmp_path, "block.layers.0.mhc_phi_fused_attn", "block.layers.2.mlp.moe_mlp.W_gate"
    )


def test_native_checkpoint_selects_the_preview_pipeline(checkpoint) -> None:
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)
    assert AutoPipeline.resolve_class(config, checkpoint) is Magi2PreviewPipeline
    assert config.primary_model_config.pretrained_config.num_layers == 40


def test_other_checkpoints_in_the_same_layout_are_not_claimed(tmp_path) -> None:
    with pytest.raises(ValueError, match="Config not found"):
        DiffusionPipelineConfig.from_pretrained(_checkpoint(tmp_path, "block.layers.0.weight"))


@pytest.mark.parametrize(
    "option, name",
    [
        (dict(quant_config={"quant_algo": "FP8", "dynamic": True}), "quantization"),
        (dict(cuda_graph_config={"enable": True}), "CUDA graphs"),
        (dict(cpu_offload_config={"enable": True}), "CPU offloading"),
        (dict(cache_config={"cache_backend": "teacache"}), "cache acceleration"),
        (dict(runtime_lora_config={"path": "lora"}), "runtime LoRA"),
        (dict(torch_compile_config={"enable_fullgraph": True}), "fullgraph"),
        (dict(parallel_config={"tp_size": 2}), "tp_size"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_unsupported_options_fail_before_the_weights_load(checkpoint, option, name) -> None:
    args = VisualGenArgs(model=checkpoint, **option)
    config = DiffusionPipelineConfig.from_pretrained(checkpoint, args=args)
    with pytest.raises(NotImplementedError, match=name):
        Magi2PreviewPipeline(config)


def test_first_frame_keeps_its_aspect_ratio_or_is_rejected() -> None:
    assert _fit_image(Image.new("RGB", (1920, 1080)), 896).size == (896, 504)
    with pytest.raises(ValueError, match="too narrow"):
        _fit_image(Image.new("RGB", (4000, 100)), 896)


def test_damaged_first_frame_is_a_client_error() -> None:
    png = BytesIO()
    Image.effect_noise((512, 512), 100).save(png, "PNG")
    # Damage the last data chunk: the file opens, and Pillow raises SyntaxError at the pixels.
    start, _, end = png.getvalue().rpartition(b"IDAT")
    damaged = start + b"\0\0\0\0" + end
    with pytest.raises(ValueError, match="could not be decoded") as error:
        Magi2PreviewPipeline._encode_image(None, damaged, 896)
    assert classify_worker_error(error.value) == "client"


def _toy_transformer(video, audio, text, timestep, *_):
    """A smooth flow that depends on all that the denoising loop controls."""
    audio_flow = torch.sin(0.3 * audio - text + timestep)
    return torch.cos(0.3 * video + text + 2 * timestep + audio.mean()), audio_flow


def test_cfg_parallel_ranks_match_one_rank(checkpoint, monkeypatch) -> None:
    monkeypatch.setattr(BasePipeline, "__init__", lambda self, _: torch.nn.Module.__init__(self))
    config = DiffusionPipelineConfig.from_pretrained(checkpoint)

    def guided_flow(**mapping) -> tuple[torch.Tensor, torch.Tensor]:
        monkeypatch.setattr(config, "visual_gen_mapping", SimpleNamespace(**mapping))
        pipeline = Magi2PreviewPipeline(config)
        pipeline.transformer = _toy_transformer
        texts = [torch.tensor(0.5), torch.tensor(0.2)]
        video, audio = torch.arange(8.0).view(4, 1, 1, 2), torch.arange(6.0).view(3, 2)
        return pipeline._denoise_step(video, audio, texts, torch.tensor(0.7), 5.0, None, None)

    sent = []
    for gather in (
        lambda out, local, group: sent.append(local.clone()),
        lambda out, local, group: out.copy_(torch.cat(sent)),
    ):
        monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
        flows = [guided_flow(cfg_size=2, cfg_group="cfg", cfg_rank=rank) for rank in (0, 1)]
    expected = guided_flow(cfg_size=1)
    for flow in flows:
        torch.testing.assert_close(flow, expected, rtol=0, atol=0)


def test_denoising_matches_the_official_sampler() -> None:
    """Noise, noise levels, guidance and solver over 100 steps, with a toy in place of the model."""
    pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(video_channels=4, audio_channels=2),
        scheduler=_scheduler(),
        audio_scheduler=_scheduler(),
        transformer=_toy_transformer,
        branches=[0, 1],
        cfg_group=None,
        validate_resolution=lambda *_: None,
        validate_parallel_vae_resolution=lambda *_: None,
        _encode_text=lambda prompt: (torch.tensor(float(prompt)), None),
        _profile_denoise_steps=enumerate,
        _release_workspaces=lambda: None,
        decode_latents=lambda latents, _: latents,
        _decode=None,
    )
    pipeline._denoise_step = partial(Magi2PreviewPipeline._denoise_step, pipeline)
    output = Magi2PreviewPipeline.forward(
        pipeline,
        "0.5",
        negative_prompt="0.2",
        height=16,
        width=32,
        num_frames=125,
        num_inference_steps=100,
        seed=42,
    )
    official = load_file(Path(__file__).parents[1] / "official_outputs.safetensors")
    torch.testing.assert_close(output.video, official["denoised"], rtol=0, atol=2e-5)
