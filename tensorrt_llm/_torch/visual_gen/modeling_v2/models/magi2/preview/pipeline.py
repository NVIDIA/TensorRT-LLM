# Copyright (c) 2026 SandAI. All Rights Reserved.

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
"""MAGI-2-preview pipeline: 10-second clips from text, or from text and a first frame."""

import copy
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from PIL import Image, ImageOps

from tensorrt_llm._torch.custom_ops.torch_custom_ops import MoERunner
from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.utils import (
    classify_worker_error,
    make_noise_generator,
    postprocess_video_tensor,
    synchronize_media_prepare_status,
)
from tensorrt_llm.inputs.utils import load_image

from ..components.attention_backends import AttentionResources
from ..components.prompt import (
    DEFAULT_NEGATIVE_PROMPT,
    FIGURE_MARK,
    add_image_reference,
    prompt_to_text,
)
from ..components.text_encoder import load_text_encoder, load_tokenizer, tokenize
from ..components.transformer import Magi2Transformer
from ..components.vae import decode_video, encode_image, load_vae
from ..config import NUM_FRAMES, VAE_SPATIAL_STRIDE, VAE_TEMPORAL_STRIDE, VIDEO_FPS
from ..weights import load_transformer_weights

# The audio latents are denoised with the video, although the pipeline does not decode them.
_NUM_AUDIO_LATENTS = 250
_AUDIO_GUIDANCE_SCALE = 7.0
# The training resolutions of the conditioning image are multiples of two latent pixels.
_IMAGE_STRIDE = 2 * VAE_SPATIAL_STRIDE
_SUPPORTED_PARALLELISM = {
    "cfg_size",
    "ulysses_size",
    "parallel_vae_size",
    "parallel_vae_split_dim",
}


def _check_config(config: DiffusionPipelineConfig) -> None:
    for name, enabled in (
        ("quantization", config.quant_config.quant_algo is not None),
        ("CUDA graphs", config.cuda_graph.enable),
        ("CPU offloading", config.cpu_offload_config.enable),
        ("cache acceleration", config.cache is not None),
        ("runtime LoRA", config.runtime_lora is not None),
        (
            "torch.compile fullgraph",
            config.torch_compile.enable and config.torch_compile.enable_fullgraph,
        ),
    ):
        if enabled:
            raise NotImplementedError(f"MAGI-2 does not support {name}.")
    for name, field in type(config.parallel).model_fields.items():
        if name not in _SUPPORTED_PARALLELISM and getattr(config.parallel, name) != field.default:
            raise NotImplementedError(f"MAGI-2 does not support parallel_config.{name}.")


def _scheduler() -> UniPCMultistepScheduler:
    return UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=7.0
    )


def _fit_image(image: Image.Image, long_side: int) -> Image.Image:
    """Scale the long side of ``image`` to ``long_side`` and letterbox the rounding error."""
    width, height = image.size
    canvas = (
        (long_side, height * long_side // width)
        if width > height
        else (width * long_side // height, long_side)
    )
    if min(canvas) < _IMAGE_STRIDE:
        raise ValueError(f"The first frame is too narrow: {width}x{height}.")
    scale = min(canvas[0] / width, canvas[1] / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    fitted = Image.new("RGB", canvas, (255, 255, 255))
    fitted.paste(
        image.resize(size, Image.Resampling.LANCZOS),
        ((canvas[0] - size[0]) // 2, (canvas[1] - size[1]) // 2),
    )
    return fitted


class Magi2PreviewPipeline(BasePipeline):
    """Generates 125 frames at 12.5 fps with classifier-free guidance.

    CFG parallelism puts one guidance branch on each half of the ranks. Ulysses splits the tokens,
    the attention heads and the experts, so the transformer weights per GPU shrink with it.
    """

    def __init__(self, pipeline_config: DiffusionPipelineConfig):
        _check_config(pipeline_config)
        self.attention_resources = AttentionResources()
        super().__init__(pipeline_config)
        vgm = pipeline_config.visual_gen_mapping
        self.cfg_group = vgm.cfg_group if vgm is not None and vgm.cfg_size > 1 else None
        # Branch 0 is conditional, branch 1 unconditional.
        self.branches = [0, 1] if self.cfg_group is None else [vgm.cfg_rank]

    def _init_transformer(self) -> None:
        self.transformer = Magi2Transformer(
            self.pipeline_config.primary_model_config, self.attention_resources
        )

    @property
    def default_generation_params(self) -> dict:
        return {
            "height": 512,
            "width": 896,
            "num_frames": NUM_FRAMES,
            "frame_rate": VIDEO_FPS,
            "num_inference_steps": 100,
            "guidance_scale": 5.0,
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        }

    @property
    def ref_slot_specs(self) -> dict[str, RefSlotSpec]:
        roles = [RoleSpec(role="first_frame", min=0, max=1)]
        return {"image_reference": RefSlotSpec(modality="image", roles=roles)}

    @property
    def default_warmup_resolutions(self) -> list[tuple[int, int]]:
        return [(512, 896)]

    @property
    def default_warmup_num_frames(self) -> list[int]:
        return [NUM_FRAMES]

    @property
    def resolution_multiple_of(self) -> tuple[int, int]:
        return VAE_SPATIAL_STRIDE, VAE_SPATIAL_STRIDE

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        # Two prompt lengths let torch.compile see that the number of tokens varies.
        for prompt in ("warmup", "warmup " * 64):
            self.forward(
                prompt,
                negative_prompt=prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                seed=0,
            )

    def load_transformer_weights(self, checkpoint_dir: str) -> dict[str, torch.Tensor]:
        loader = WeightLoader(components="transformer")
        return loader.load_weights(str(Path(checkpoint_dir) / "preview"), self.mapping)

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        load_transformer_weights(self.transformer, weights)
        self.transformer.eval()

    def load_standard_components(
        self, checkpoint_dir: str, device: torch.device, skip_components: list | None = None, **_
    ) -> None:
        skip_components = skip_components or []
        if "text_encoder" not in skip_components:
            text_dir = str(Path(checkpoint_dir) / "text_encoder")
            self.tokenizer = load_tokenizer(text_dir)
            # The encoder takes about 50 GB, so only one rank holds it and broadcasts the features.
            if self.rank == 0:
                self.text_encoder = load_text_encoder(text_dir, device)
        if "vae" not in skip_components:
            self.vae = load_vae(checkpoint_dir, device, self.dtype)
            # The parallel VAE replaces modules of self.vae and limits the frame size. A first frame
            # can have any aspect ratio, so it takes this copy, which shares the weights.
            shared = {id(p): p for p in self.vae.parameters()}
            self.image_vae = copy.deepcopy(self.vae, shared)
        self.scheduler, self.audio_scheduler = _scheduler(), _scheduler()

    def classify_request_failure(self, exc: BaseException) -> str | None:
        return classify_worker_error(exc)

    def infer(self, req: Any) -> PipelineOutput:
        prompts = [req.prompt] if isinstance(req.prompt, str) else req.prompt
        if len(prompts) != 1 or req.params.num_images_per_prompt != 1:
            raise ValueError("MAGI-2 generates one video per request.")
        if req.params.frame_rate != VIDEO_FPS:
            raise ValueError(
                f"MAGI-2-preview generates {VIDEO_FPS} fps, not {req.params.frame_rate}."
            )
        images = req.params.image_reference
        return self.forward(
            prompts[0],
            negative_prompt=req.params.negative_prompt,
            image=images[0].content if images else None,
            height=req.params.height,
            width=req.params.width,
            num_frames=req.params.num_frames,
            num_inference_steps=req.params.num_inference_steps,
            guidance_scale=req.params.guidance_scale,
            seed=req.params.seed,
        )

    def _encode_text(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """[S,5120] features of ``prompt`` and the [1,5120] mean over its image reference."""
        ids, mark = tokenize(self.tokenizer, prompt_to_text(prompt), FIGURE_MARK)
        shape = (ids.shape[1], self.config.text_channels)
        features = error = None
        try:
            features = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
            if self.rank == 0 and ids.numel():
                out = self.text_encoder(input_ids=ids.to(self.device), use_cache=False)
                features = out.last_hidden_state[0]
        except Exception as exc:
            error = exc
        synchronize_media_prepare_status(error)
        if self.world_size > 1 and ids.numel():
            dist.broadcast(features, src=0)
        image_mark = (
            features[mark].mean(0, keepdim=True) if mark else features.new_zeros(1, shape[1])
        )
        return features, image_mark

    def _encode_image(self, image: Any, long_side: int) -> torch.Tensor:
        """[48,1,h,w] latents of a first frame, which keeps its own aspect ratio."""
        try:
            if isinstance(image, bytes):
                image = Image.open(BytesIO(image))
            image = ImageOps.exif_transpose(load_image(image))
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"The first frame could not be decoded: {exc}") from exc
        image = _fit_image(image, long_side)
        pixels = VideoProcessor(vae_scale_factor=_IMAGE_STRIDE).preprocess(image)
        # The official code rounds the pixels to BF16 and then encodes them in FP32.
        pixels = pixels.unsqueeze(2).to(self.device, torch.bfloat16)
        return encode_image(self.image_vae, pixels)[0]

    def _denoise_step(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        texts: list[torch.Tensor],
        timestep: torch.Tensor,
        guidance_scale: float,
        image: torch.Tensor | None,
        image_mark: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = [
            self.transformer(video, audio, texts[branch], timestep, image, image_mark)
            for branch in self.branches
        ]
        flows = torch.stack([torch.cat([part.flatten() for part in flow]) for flow in outputs])
        if self.cfg_group is not None:
            local, flows = flows, flows.new_empty(2, flows.shape[1])
            dist.all_gather_into_tensor(flows, local, group=self.cfg_group)
        video_flows, audio_flows = flows.split([video.numel(), audio.numel()], dim=1)
        video_flow = video_flows[1] + guidance_scale * (video_flows[0] - video_flows[1])
        audio_flow = audio_flows[1] + _AUDIO_GUIDANCE_SCALE * (audio_flows[0] - audio_flows[1])
        return video_flow.view_as(video), audio_flow.view_as(audio)

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        return postprocess_video_tensor(decode_video(self.vae, latents, self.dtype))

    @torch.inference_mode()
    def forward(
        self,
        prompt: str,
        *,
        height: int,
        width: int,
        num_frames: int,
        num_inference_steps: int,
        seed: int,
        guidance_scale: float = 5.0,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        image: Any = None,
    ) -> PipelineOutput:
        self.validate_resolution(height, width, num_frames)
        self.validate_parallel_vae_resolution(height, width)
        if num_frames != NUM_FRAMES:
            raise ValueError(f"MAGI-2-preview generates {NUM_FRAMES} frames, not {num_frames}.")
        timer = CudaPhaseTimer()
        timer.mark_pre_start()

        image_latents = None
        if image is not None:
            error = None
            try:
                image_latents = self._encode_image(image, max(height, width))
            except Exception as exc:
                error = exc
            synchronize_media_prepare_status(error)
            prompt = add_image_reference(prompt)
        text, image_mark = self._encode_text(prompt)
        texts = [text, self._encode_text(negative_prompt)[0]]

        config = self.config
        shape = (
            config.video_channels,
            (num_frames - 1) // VAE_TEMPORAL_STRIDE + 1,
            height // VAE_SPATIAL_STRIDE,
            width // VAE_SPATIAL_STRIDE,
        )
        generator = make_noise_generator(seed, self.device)
        video = randn_tensor((1, *shape), generator, self.device, torch.float32)[0]
        shape = (_NUM_AUDIO_LATENTS, config.audio_channels)
        audio = randn_tensor((1, *shape), generator, self.device, torch.float32)[0]

        # The flow shift of the schedulers is applied to these evenly spaced noise levels.
        sigmas = np.linspace(0.999, 0, num_inference_steps + 1)[:-1]
        for scheduler in (self.scheduler, self.audio_scheduler):
            scheduler.set_timesteps(sigmas=sigmas, device=self.device)
            scheduler.set_begin_index(0)

        timer.mark_denoise_start()
        try:
            for _, timestep in self._profile_denoise_steps(self.scheduler.timesteps):
                video_flow, audio_flow = self._denoise_step(
                    video,
                    audio,
                    texts,
                    timestep / self.scheduler.config.num_train_timesteps,
                    guidance_scale,
                    image_latents,
                    image_mark,
                )
                video = self.scheduler.step(video_flow, timestep, video, return_dict=False)[0]
                audio = self.audio_scheduler.step(audio_flow, timestep, audio, return_dict=False)[0]
        finally:
            self._release_workspaces()
        timer.mark_post_start()

        frames = self.decode_latents(video[None], self._decode)
        timer.mark_end()
        return timer.fill(PipelineOutput(video=frames, frame_rate=VIDEO_FPS))

    def _release_workspaces(self) -> None:
        """Free the kernel workspaces, whose size depends on the number of tokens of a request.

        This also drops the cuDNN graphs and the FlashInfer plans, which the next request rebuilds.
        """
        self.attention_resources.clear()
        MoERunner.clear_all_workspaces()

    def cleanup(self) -> None:
        self._release_workspaces()
        super().cleanup()
