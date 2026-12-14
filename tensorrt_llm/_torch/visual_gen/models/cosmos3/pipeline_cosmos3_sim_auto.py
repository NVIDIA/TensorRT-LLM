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
"""Cosmos3 causal camera-rig pipeline (Cosmos3-Nano-Sim-Auto).

Generates a synchronized multi-camera driving video from per-camera captions, per-camera control
videos and the initial RGB frame of every camera, chunk by chunk:

* chunk 0 is the conditioning latent frame 0 of every camera; it is not denoised, only written
  into the rollout memory by one clean forward;
* every later chunk of ``frames_per_chunk`` latent frames (the last one clipped) is denoised by
  the checkpoint's few-step stochastic sampler, reading the captions, the memory (chunk 0 and
  the previous chunk) and itself; then one clean forward writes it into the memory (skipped for
  the last chunk).

The request surface is the multiview pipeline's (``extra_params['multiview']``) with the
checkpoint's fixed sampling: ``image2video`` with a control video on every camera, the sampler's
step count and guidance 1.
"""

import dataclasses
from types import SimpleNamespace
from typing import Callable, Dict, List, Tuple

import torch

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.utils import synchronize_media_prepare_status
from tensorrt_llm.logger import logger

from .causal_vae import CausalVideoDecoder, CausalVideoEncoder
from .defaults import COSMOS3_EXTRA_SPECS
from .guardrails import COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT, check_multiview_video_safety
from .multiview_attention import Cosmos3RollingSegment
from .multiview_inputs import (
    Cosmos3MultiviewPrompts,
    build_per_view_prompts,
    multiview_latent_shape,
    rig_view_ids,
    tokenize_per_view_prompts,
)
from .multiview_request import (
    DEFAULT_FLOW_SHIFT,
    MULTIVIEW_EXTRA_PARAM,
    TEMPORAL_COMPRESSION,
    Cosmos3MultiviewRequest,
    frames_to_uint8,
    normalize_levels,
    resolve_multiview_request,
)
from .multiview_rolling import Cosmos3RollingForward
from .pipeline_cosmos3_multiview import (
    CONTROL_HINT_NAMES,
    MULTIVIEW_MEDIA_DESCRIPTION,
    USE_GUARDRAILS_EXTRA_PARAM,
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from .sim_auto import (
    CausalChunk,
    Cosmos3SimAutoConfig,
    FixedStepSDESampler,
    causal_chunks,
    chunk_initial_noise,
)

SIM_AUTO_MODEL_MODE = "image2video"
SIM_AUTO_REQUEST_DESCRIPTION = (
    "Cameras of the request: model_mode 'image2video', views [{camera_key, caption, control, "
    "vision}] with a control and an initial-frame vision on every camera, optional "
    "control_guidance (1.0). per_view_negative_prompt and flow_shift are not accepted (fixed "
    "four-step sampler at guidance 1). " + MULTIVIEW_MEDIA_DESCRIPTION
)


def check_sim_auto_request(request: Cosmos3MultiviewRequest, config: Cosmos3SimAutoConfig) -> None:
    """Refuse a request the causal checkpoint does not generate.

    Raises:
        ValueError: unless the request is ``image2video`` with a control on every camera, runs
            the checkpoint's step count at guidance 1 and sets no negative prompt or
            flow_shift.
    """
    problems = []
    if request.model_mode != SIM_AUTO_MODEL_MODE:
        problems.append(
            f"model_mode must be {SIM_AUTO_MODEL_MODE!r} (the initial frame of every camera), "
            f"got {request.model_mode!r}"
        )
    if not request.has_control:
        problems.append("every camera needs a control video")
    if request.num_inference_steps != config.num_steps:
        problems.append(
            f"num_inference_steps must be {config.num_steps} (the checkpoint's fixed sampler), "
            f"got {request.num_inference_steps}"
        )
    if request.guidance_scale != 1.0:
        problems.append(
            "guidance_scale must be 1 (distilled without classifier-free guidance), got "
            f"{request.guidance_scale:g}"
        )
    if request.flow_shift != DEFAULT_FLOW_SHIFT:
        problems.append("flow_shift is not used by the fixed-step sampler; leave it unset")
    if request.per_view_negative_prompt is not None:
        problems.append("per_view_negative_prompt is not used (no unconditional branch)")
    if problems:
        raise ValueError("Cosmos3 Sim-Auto request: " + "; ".join(problems) + ".")


@register_pipeline(
    "Cosmos3SimAutoPipeline",
    hf_ids=["nvidia/Cosmos3-Nano-Sim-Auto"],
    defaults={"enable_torch_compile": False},
    doc="Cosmos3 causal multiview (camera-rig) world models, generated chunk by chunk.",
)
class Cosmos3SimAutoPipeline(Cosmos3MultiviewPipeline):
    supports_streaming = True

    def __init__(self, pipeline_config) -> None:
        super().__init__(pipeline_config)
        if self.transformer.sim_auto is None:
            raise ValueError(
                "Cosmos3SimAutoPipeline requires a transformer config with a "
                "'cosmos3_nano_sim_auto' block (a causal multiview checkpoint)."
            )
        vgm = getattr(pipeline_config, "visual_gen_mapping", None)
        if vgm is not None and vgm.cfg_size > 1:
            raise NotImplementedError(
                "Cosmos3SimAutoPipeline has no unconditional branch to run in parallel: set "
                "parallel_config cfg_size to 1."
            )

    @property
    def sim_auto(self) -> Cosmos3SimAutoConfig:
        return self.transformer.sim_auto

    def _setup_cuda_graphs(self) -> None:
        if self.pipeline_config.cuda_graph.enable:
            raise NotImplementedError(
                "Cosmos3SimAutoPipeline does not support CUDA graphs; disable "
                "cuda_graph_config.enable."
            )

    def torch_compile(self) -> None:
        if self.pipeline_config.extra_attrs.get("enable_torch_compile", False):
            raise NotImplementedError(
                "Cosmos3SimAutoPipeline runs eager; unset pipeline_config enable_torch_compile."
            )

    @property
    def extra_param_specs(self) -> Dict[str, ExtraParamSchema]:
        specs = super().extra_param_specs
        specs[MULTIVIEW_EXTRA_PARAM] = specs[MULTIVIEW_EXTRA_PARAM].model_copy(
            update={"description": SIM_AUTO_REQUEST_DESCRIPTION}
        )
        return specs

    @property
    def default_generation_params(self) -> dict:
        # The checkpoint's fixed sampler and guidance; the 480p 16:9 bucket at 30 fps.
        config = self.transformer.sim_auto
        return {
            "height": 480,
            "width": 832,
            "num_frames": 93,
            "num_inference_steps": config.num_steps,
            "guidance_scale": config.default_guidance,
            "frame_rate": config.default_fps,
        }

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """One request on every rig camera, in checkpoint order, with mid-gray media.

        Every camera carries the same single mid-gray uint8 frame as its control (padded to
        ``num_frames``) and its initial frame. ``steps`` is ignored: the sampler's step count
        is fixed.
        """
        del steps
        defaults = self.default_generation_params
        cameras = list(self.transformer.multiview_rig.camera_ids)
        frame = torch.full((1, height, width, 3), 128, dtype=torch.uint8)
        params = SimpleNamespace(
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=defaults["num_inference_steps"],
            guidance_scale=defaults["guidance_scale"],
            frame_rate=defaults["frame_rate"],
            seed=42,
            extra_params={
                MULTIVIEW_EXTRA_PARAM: {
                    "model_mode": SIM_AUTO_MODEL_MODE,
                    "views": [
                        {
                            "camera_key": camera,
                            "caption": "warmup",
                            "control": frame,
                            "vision": frame,
                        }
                        for camera in cameras
                    ],
                }
            },
        )
        request = resolve_multiview_request("", params, max_views=len(cameras))
        self.forward(request, use_guardrails=False)

    def build_prompts(
        self, request: Cosmos3MultiviewRequest
    ) -> Tuple[Cosmos3MultiviewPrompts, List[List[int]], List[List[int]]]:
        """Per-camera captions and their chat-template ids, as the checkpoint was trained.

        The captions are tokenized after the checkpoint's camera system prompt and carry the
        control sentence only when the checkpoint asks for it. There is no unconditional
        branch, so the unconditional ids are empty.
        """
        config = self.sim_auto
        prompts = build_per_view_prompts(
            [view.caption.strip() for view in request.views],
            request.camera_keys,
            caption_task=config.system_prompt_rgb,
            negative_prompt=None,
            fps=int(request.fps),
            num_frames=request.num_frames,
            height=request.height,
            width=request.width,
            aspect_ratio=request.aspect_ratio,
            control_hint_names=CONTROL_HINT_NAMES,
            emphasize_control=config.emphasize_control_in_prompt,
            use_system_prompt=True,
        )
        cond_ids, _ = tokenize_per_view_prompts(prompts, self.tokenizer)
        return prompts, cond_ids, []

    def infer(self, req) -> PipelineOutput:
        """Generate one request; a request with a ``partial_output_callback`` streams its chunks.

        The callback (set on rank 0 by the executor for a streaming request) receives every
        chunk's frames as a :class:`PipelineOutput` as soon as they are decoded, and the request
        returns no video.
        """
        self._partial_output_callback = getattr(req, "partial_output_callback", None)
        try:
            return super().infer(req)
        finally:
            self._partial_output_callback = None

    @torch.no_grad()
    def forward(
        self,
        request: Cosmos3MultiviewRequest,
        *,
        use_guardrails: bool = COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM].default,
    ) -> PipelineOutput:
        """Generate ``request`` chunk by chunk, screened by the guardrails unless disabled.

        Every chunk's control frames are VAE-encoded when the chunk is generated and its frames
        are VAE-decoded as soon as it is final, each camera through its own causal encoder and
        decoder, so the memory does not grow with the video length apart from the returned video.
        When the VAE is CPU-offloaded, the cameras' encoder and decoder caches also wait in host
        memory between chunks.
        When streaming (see :meth:`infer`) each chunk's frames are passed to the callback, after
        the guardrail check of that chunk, instead of being collected.
        """
        if not isinstance(request, Cosmos3MultiviewRequest):
            raise TypeError("Cosmos3SimAutoPipeline.forward takes a Cosmos3MultiviewRequest.")
        config = self.sim_auto
        check_sim_auto_request(request, config)
        use_guardrails = use_guardrails and not self.guardrails_disabled
        if use_guardrails and self._is_text_blocked(request):
            return PipelineOutput()
        stream = getattr(self, "_partial_output_callback", None)
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        num_views = len(request.views)
        view_ids = rig_view_ids(
            request.camera_keys,
            self.transformer.multiview_rig.camera_ids,
            self.transformer.multiview_rig.num_embeddings,
        ).to(self.device)
        _, frames_per_view, latent_h, latent_w = multiview_latent_shape(
            num_views, request.num_frames, request.height, request.width
        )
        frames_per_view //= num_views
        _, cond_ids, _ = self.build_prompts(request)

        prepare_error = None
        model_inputs = None
        try:
            control_pixels, target_pixels = self.prepare_view_media(request)
            # Only the initial frame is a condition; every later latent frame is generated.
            condition = self.encode_views([pixels[:, :1] for pixels in target_pixels])
            del target_pixels
            model_inputs = (control_pixels, condition, self._text_inputs(cond_ids))
        except Exception as exc:
            prepare_error = exc
        try:
            synchronize_media_prepare_status(prepare_error)
        finally:
            prepare_error = None
        control_pixels, condition, text = model_inputs
        del model_inputs

        timer.mark_denoise_start()
        decodes = self.rank == 0
        video = None
        if decodes and stream is None:
            video = torch.empty(
                (1, num_views * request.num_frames, request.height, request.width, 3),
                dtype=torch.uint8,
                device=self.device,
            )
        offload = self._offloads_vae()
        encoders = [CausalVideoEncoder(self.vae, offload=offload) for _ in range(num_views)]
        decoders = (
            [CausalVideoDecoder(self.vae, offload=offload) for _ in range(num_views)]
            if decodes
            else []
        )
        blocked = []

        def finish(chunk: CausalChunk, latent: torch.Tensor) -> None:
            if not decodes or blocked:
                return
            frames = self._decode_chunk(decoders, latent, num_views)
            if video is not None:
                rows = chunk.video_frames(TEMPORAL_COMPRESSION)
                video.view(num_views, request.num_frames, *video.shape[2:])[
                    :, rows.start : rows.stop
                ] = frames.view(num_views, len(rows), *frames.shape[2:])
                return
            if use_guardrails and self.safety_checker is not None:
                with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                    frames = check_multiview_video_safety(frames, num_views, self.safety_checker)
                if frames is None:
                    blocked.append(chunk.index)
                    return
            stream(PipelineOutput(video=frames, frame_rate=request.fps))

        try:
            self._rollout(
                request,
                lambda chunk: self._encode_control_chunk(encoders, control_pixels, chunk),
                condition,
                text,
                view_ids=view_ids,
                num_views=num_views,
                frames_per_view=frames_per_view,
                latent_hw=(latent_h, latent_w),
                on_chunk=finish,
            )
        finally:
            self.transformer.reset_cache()

        timer.mark_post_start()
        if blocked:
            raise RuntimeError(
                f"Cosmos3 Sim-Auto: the video guardrail rejected chunk {blocked[0]}; the stream "
                "stopped before it."
            )
        if video is not None and use_guardrails and self.safety_checker is not None:
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                video = check_multiview_video_safety(video, num_views, self.safety_checker)
        timer.mark_end()
        return timer.fill(PipelineOutput(video=video, frame_rate=request.fps))

    def _offloads_vae(self) -> bool:
        """Whether the VAE is CPU-offloaded; its per-camera feature caches then wait on the host."""
        return PipelineComponent.VAE.value in self.offloader.requested_components()

    def _encode_control_chunk(
        self,
        encoders: List[CausalVideoEncoder],
        control_pixels: List[torch.Tensor],
        chunk: CausalChunk,
    ) -> torch.Tensor:
        """A chunk's control latents, float32 ``[1, C, V*n, h, w]`` camera-major (as
        :meth:`encode_views` of the whole control video, restricted to the chunk)."""
        mean, inv_std = self._latent_scale()
        rows = chunk.video_frames(TEMPORAL_COMPRESSION)
        latents = []
        for encoder, levels in zip(encoders, control_pixels, strict=True):
            video = normalize_levels(levels[:, rows.start : rows.stop], self.device)
            with self.offloader.context_if_requested(PipelineComponent.VAE.value):
                mu = encoder(video.to(self.vae.dtype))
            latents.append(((mu - mean) * inv_std).contiguous().float())
            del video
        return torch.cat(latents, dim=2)

    def _decode_chunk(
        self, decoders: List[CausalVideoDecoder], latent: torch.Tensor, num_views: int
    ) -> torch.Tensor:
        """A final chunk ``[1, C, V*n, h, w]`` -> uint8 ``[1, V*f, H, W, 3]`` camera-major (as
        :meth:`decode_views` of the whole video, restricted to the chunk)."""
        mean, inv_std = self._latent_scale()
        frames = []
        for decoder, view_latent in zip(decoders, latent.chunk(num_views, dim=2), strict=True):
            z = view_latent.to(self.vae.dtype) / inv_std + mean
            with self.offloader.context_if_requested(PipelineComponent.VAE.value):
                decoded = decoder(z).float()
            frames.append(frames_to_uint8(((1.0 + decoded) / 2).clamp(0, 1)[0]))
        return torch.cat(frames, dim=0).unsqueeze(0)

    def _rollout(
        self,
        request: Cosmos3MultiviewRequest,
        control_chunk: Callable[[CausalChunk], torch.Tensor],
        condition: torch.Tensor,
        text: MultiviewTextInputs,
        *,
        view_ids: torch.Tensor,
        num_views: int,
        frames_per_view: int,
        latent_hw: Tuple[int, int],
        on_chunk: Callable[[CausalChunk, torch.Tensor], None],
    ) -> None:
        """Generate every chunk and pass it to ``on_chunk`` once it is final.

        ``control_chunk(chunk)`` gives the chunk's float32 control latents ``[1, C, V*n, h, w]``;
        ``condition`` ``[1, C, V, h, w]`` is latent frame 0 of every camera, which is chunk 0.
        ``on_chunk(chunk, latent)`` receives the chunk's float32 latent ``[1, C, V*n, h, w]``,
        camera-major, before the chunk is written into the memory.
        """
        config = self.sim_auto
        transformer = self.transformer
        latent_h, latent_w = latent_hw
        Hp, Wp, _, _ = transformer._pad_to_patch_size(latent_h, latent_w)
        sampler = FixedStepSDESampler(config.sigmas, config.num_train_timesteps, self.device)
        cache = transformer.begin_rolling(
            text.text_ids,
            text.text_mask,
            tokens_per_frame=Hp * Wp,
            timestep=torch.tensor([config.sigmas[0]], dtype=torch.float32, device=self.device),
            dtype=self.dtype,
            offload_context=self.offloader.context_if_requested,
        )
        chunks = causal_chunks(frames_per_view, config.frames_per_chunk)
        channels = condition.shape[1]
        logger.info(
            f"Cosmos3 Sim-Auto: {num_views} cameras, {frames_per_view} latent frames in "
            f"{len(chunks)} chunks."
        )
        for chunk in chunks:
            segment = Cosmos3RollingSegment(start=chunk.start, num_frames=chunk.num_frames)
            control = control_chunk(chunk).to(self.dtype)
            is_last = chunk.index == len(chunks) - 1
            inputs = transformer.rolling_forward_inputs(
                cache,
                segment,
                Hp=Hp,
                Wp=Wp,
                fps=request.fps,
                write_memory=not is_last,
                device=self.device,
                dtype=self.dtype,
            )
            if chunk.index == 0:
                x = condition.float()
            else:
                denoise_inputs = dataclasses.replace(inputs, kv_destinations=None)
                shape = (1, channels, num_views * chunk.num_frames, latent_h, latent_w)
                x = chunk_initial_noise(request.seed, chunk.start, shape, self.device)
                for step_index in range(sampler.num_steps):
                    velocity = self._chunk_velocity(
                        x,
                        sampler.timestep(step_index),
                        control,
                        denoise_inputs,
                        view_ids=view_ids,
                        fps=request.fps,
                        noisy=True,
                    )
                    x = sampler.step(
                        x, velocity, step_index, seed=request.seed, chunk_start=chunk.start
                    )
            on_chunk(chunk, x)
            if not is_last:
                # The clean chunk enters the memory: no timestep embedding, output unused.
                self._chunk_velocity(
                    x,
                    0.0,
                    control,
                    inputs,
                    view_ids=view_ids,
                    fps=request.fps,
                    noisy=False,
                )
                cache.commit(segment)

    def _chunk_velocity(
        self,
        x: torch.Tensor,
        raw_timestep: float,
        control: torch.Tensor,
        inputs: Cosmos3RollingForward,
        *,
        view_ids: torch.Tensor,
        fps: float,
        noisy: bool,
    ) -> torch.Tensor:
        """One forward on a chunk's target ``x`` ``[1, C, V*n, h, w]``; the float32 velocity."""
        raw = torch.tensor([raw_timestep], dtype=torch.float32, device=self.device)
        noisy_frame_mask = None
        if not noisy:
            noisy_frame_mask = torch.zeros(
                1, 1, x.shape[2], 1, 1, device=self.device, dtype=self.dtype
            )
        result = self.transformer(
            hidden_states=x.to(self.dtype),
            timestep=raw / self.sim_auto.num_train_timesteps,
            raw_timestep=raw,
            text_ids=None,
            text_mask=None,
            video_shape=tuple(x.shape[2:]),
            fps=fps,
            noisy_frame_mask=noisy_frame_mask,
            offload_context=self.offloader.context_if_requested,
            control_latents=control,
            view_ids=view_ids,
            rolling=inputs,
        )
        return result.video.float()
