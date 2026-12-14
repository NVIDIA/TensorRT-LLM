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
import functools
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantSchedule,
)
from tensorrt_llm._torch.visual_gen.utils import synchronize_media_prepare_status
from tensorrt_llm.logger import logger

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
    Cosmos3MultiviewRequest,
    resolve_multiview_request,
    validate_multiview_extra_param,
)
from .multiview_rolling import Cosmos3RollingForward
from .pipeline_cosmos3_multiview import (
    CONTROL_HINT_NAMES,
    MULTIVIEW_MEDIA_DESCRIPTION,
    USE_GUARDRAILS_EXTRA_PARAM,
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from .sim_auto import Cosmos3SimAutoConfig, FixedStepSDESampler, causal_chunks, chunk_initial_noise

SIM_AUTO_MODEL_MODE = "image2video"
# The Ulysses degrees validated against one GPU are 1 and 2.
MAX_SIM_AUTO_ULYSSES_SIZE = 2
SIM_AUTO_REQUEST_DESCRIPTION = (
    "Cameras of the request: model_mode 'image2video', views [{camera_key, caption, control, "
    "vision}] with a control and an initial-frame vision on every camera, optional "
    "control_guidance (1.0). per_view_negative_prompt and flow_shift are not accepted (fixed "
    "four-step sampler at guidance 1). " + MULTIVIEW_MEDIA_DESCRIPTION
)


def _mode_and_media_problems(
    model_mode: Optional[str], has_control: bool, flow_shift: float, negative_prompt
) -> List[str]:
    """What the causal checkpoint refuses in a request's ``extra_params['multiview']`` block."""
    problems = []
    if model_mode != SIM_AUTO_MODEL_MODE:
        problems.append(
            f"model_mode must be {SIM_AUTO_MODEL_MODE!r} (the initial frame of every camera), "
            f"got {model_mode!r}"
        )
    if not has_control:
        problems.append("every camera needs a control video")
    if flow_shift != DEFAULT_FLOW_SHIFT:
        problems.append("flow_shift is not used by the fixed-step sampler; leave it unset")
    if negative_prompt is not None:
        problems.append("per_view_negative_prompt is not used (no unconditional branch)")
    return problems


def validate_sim_auto_extra_param(value: Any, probe_media: bool = True, **multiview_kwargs) -> None:
    """Check of ``extra_params["multiview"]`` for the causal checkpoint, before enqueue.

    :func:`validate_multiview_extra_param` (with ``multiview_kwargs``), then the block checks
    of :func:`check_sim_auto_request`: ``image2video`` with a control on every camera and no
    ``flow_shift`` or ``per_view_negative_prompt``. The step count and guidance scale are
    request fields outside the block; the pipeline defaults are the checkpoint's values.

    Raises:
        ValueError: on a block either check refuses.
    """
    validate_multiview_extra_param(value, probe_media, **multiview_kwargs)
    views = value["views"]
    flow_shift = value.get("flow_shift")
    problems = _mode_and_media_problems(
        value["model_mode"],
        all(view.get("control") is not None for view in views),
        DEFAULT_FLOW_SHIFT if flow_shift is None else flow_shift,
        value.get("per_view_negative_prompt"),
    )
    if problems:
        raise ValueError("Cosmos3 Sim-Auto: " + "; ".join(problems) + ".")


def check_sim_auto_request(request: Cosmos3MultiviewRequest, config: Cosmos3SimAutoConfig) -> None:
    """Refuse a request the causal checkpoint does not generate.

    Raises:
        ValueError: unless the request is ``image2video`` with a control on every camera, runs
            the checkpoint's step count at guidance 1 and sets no negative prompt or
            flow_shift.
    """
    problems = _mode_and_media_problems(
        request.model_mode,
        request.has_control,
        request.flow_shift,
        request.per_view_negative_prompt,
    )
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
    if problems:
        raise ValueError("Cosmos3 Sim-Auto request: " + "; ".join(problems) + ".")


def check_sim_auto_pipeline_config(pipeline_config) -> None:
    """Refuse, before any model is built, the load options the causal pipeline does not run.

    Raises:
        NotImplementedError: with CFG parallelism, a Ulysses degree above 2 (the tested
            degrees are 1 and 2), or a ``quant_config`` or ``quant_attention_config`` with
            ``ignore_steps`` (the chunk loop publishes no denoising step, so excluded steps
            would still run quantized).
    """
    vgm = getattr(pipeline_config, "visual_gen_mapping", None)
    if vgm is not None and vgm.cfg_size > 1:
        raise NotImplementedError(
            "Cosmos3SimAutoPipeline has no unconditional branch to run in parallel: set "
            "parallel_config cfg_size to 1."
        )
    if vgm is not None and vgm.ulysses_size > MAX_SIM_AUTO_ULYSSES_SIZE:
        raise NotImplementedError(
            f"Cosmos3SimAutoPipeline supports parallel_config ulysses_size 1 or "
            f"{MAX_SIM_AUTO_ULYSSES_SIZE}, got {vgm.ulysses_size}."
        )
    for name, config in getattr(pipeline_config, "model_configs", {}).items():
        schedule = TransformerQuantSchedule.from_config(config)
        if schedule.linear or schedule.attention:
            raise NotImplementedError(
                "Cosmos3SimAutoPipeline does not support quant_config.ignore_steps or "
                f"attention_config.quant_attention_config.ignore_steps ({name}); its fixed "
                "four-step sampler runs every step with the same precision."
            )


@register_pipeline(
    "Cosmos3SimAutoPipeline",
    hf_ids=["nvidia/Cosmos3-Nano-Sim-Auto"],
    defaults={"enable_torch_compile": False},
    doc="Cosmos3 causal multiview (camera-rig) world models, generated chunk by chunk.",
)
class Cosmos3SimAutoPipeline(Cosmos3MultiviewPipeline):
    # A rollout runs up to six graph keys at 30 fps (chunk 0, the first chunk's denoise and
    # memory-write forwards, the steady-state pair, the clipped last chunk); keep them all.
    MAX_CUDA_GRAPHS = 8

    def __init__(self, pipeline_config) -> None:
        check_sim_auto_pipeline_config(pipeline_config)
        super().__init__(pipeline_config)
        if self.transformer.sim_auto is None:
            raise ValueError(
                "Cosmos3SimAutoPipeline requires a transformer config with a "
                "'cosmos3_nano_sim_auto' block (a causal multiview checkpoint)."
            )

    @property
    def sim_auto(self) -> Cosmos3SimAutoConfig:
        return self.transformer.sim_auto

    def torch_compile(self) -> None:
        """Compile as the multiview pipeline does; refuse ``torch_compile_config.enable_fullgraph``.

        The rolling-memory write runs outside the compiled graph (``torch.compiler.disable``),
        so every forward that writes memory has a graph break, which fullgraph forbids.
        """
        if self.pipeline_config.extra_attrs.get("enable_torch_compile", False) and getattr(
            self.pipeline_config.torch_compile, "enable_fullgraph", False
        ):
            raise ValueError(
                "Cosmos3SimAutoPipeline does not support torch_compile_config.enable_fullgraph: "
                "the rolling-memory write is a graph break. Set enable_fullgraph: false."
            )
        super().torch_compile()

    @property
    def extra_param_specs(self) -> Dict[str, ExtraParamSchema]:
        specs = super().extra_param_specs
        multiview = specs[MULTIVIEW_EXTRA_PARAM]
        # Same bound arguments (picklable), with the causal checks added.
        validator = functools.partial(
            validate_sim_auto_extra_param,
            *multiview.validator.args,
            **multiview.validator.keywords,
        )
        specs[MULTIVIEW_EXTRA_PARAM] = multiview.model_copy(
            update={"description": SIM_AUTO_REQUEST_DESCRIPTION, "validator": validator}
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

    @torch.no_grad()
    def forward(
        self,
        request: Cosmos3MultiviewRequest,
        *,
        use_guardrails: bool = COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM].default,
    ) -> PipelineOutput:
        """Generate ``request`` chunk by chunk, screened by the guardrails unless disabled."""
        if not isinstance(request, Cosmos3MultiviewRequest):
            raise TypeError("Cosmos3SimAutoPipeline.forward takes a Cosmos3MultiviewRequest.")
        config = self.sim_auto
        check_sim_auto_request(request, config)
        use_guardrails = use_guardrails and not self.guardrails_disabled
        if use_guardrails and self._is_text_blocked(request):
            return PipelineOutput()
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

        prepare_error = None
        model_inputs = None
        try:
            _, cond_ids, _ = self.build_prompts(request)
            control_pixels, target_pixels = self.prepare_view_media(request)
            control_x0 = self.encode_views(control_pixels)
            target_x0 = self.encode_views(target_pixels)
            del control_pixels, target_pixels
            model_inputs = (control_x0, target_x0, self._text_inputs(cond_ids))
        except Exception as exc:
            prepare_error = exc
        try:
            synchronize_media_prepare_status(prepare_error)
        finally:
            prepare_error = None
        control_x0, target_x0, text = model_inputs
        del model_inputs

        timer.mark_denoise_start()
        try:
            latent = self._rollout(
                request,
                control_x0,
                target_x0,
                text,
                view_ids=view_ids,
                num_views=num_views,
                frames_per_view=frames_per_view,
                latent_hw=(latent_h, latent_w),
            )
        finally:
            self.transformer.reset_cache()

        timer.mark_post_start()
        video = self.decode_latents(
            latent, lambda value: self.decode_views(value, num_views, request.num_frames)
        )
        if use_guardrails and self.rank == 0 and self.safety_checker is not None:
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                video = check_multiview_video_safety(video, num_views, self.safety_checker)
        timer.mark_end()
        return timer.fill(PipelineOutput(video=video, frame_rate=request.fps))

    def _rollout(
        self,
        request: Cosmos3MultiviewRequest,
        control_x0: torch.Tensor,
        target_x0: torch.Tensor,
        text: MultiviewTextInputs,
        *,
        view_ids: torch.Tensor,
        num_views: int,
        frames_per_view: int,
        latent_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Generate every chunk; returns the float32 latent ``[1, C, V*T, h, w]``, camera-major.

        Latent frame 0 of every camera is the encoded initial frame.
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
            # CUDA graphs read the memory in place: keep its buffers for the next rollout.
            reuse_buffers=PipelineComponent.TRANSFORMER.value
            in getattr(self, "_cuda_graph_runners", {}),
        )
        latent = target_x0.float().clone()
        chunks = causal_chunks(frames_per_view, config.frames_per_chunk)
        channels = latent.shape[1]
        logger.info(
            f"Cosmos3 Sim-Auto: {num_views} cameras, {frames_per_view} latent frames in "
            f"{len(chunks)} chunks."
        )
        for chunk in chunks:
            segment = Cosmos3RollingSegment(start=chunk.start, num_frames=chunk.num_frames)
            frames = [
                view * frames_per_view + frame
                for view in range(num_views)
                for frame in chunk.frames
            ]
            control = control_x0[:, :, frames].to(self.dtype)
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
            if chunk.index > 0:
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
                latent[:, :, frames] = x
            if not is_last:
                # The clean chunk enters the memory: no timestep embedding, output unused.
                self._chunk_velocity(
                    latent[:, :, frames],
                    0.0,
                    control,
                    inputs,
                    view_ids=view_ids,
                    fps=request.fps,
                    noisy=False,
                )
                cache.commit(segment)
        return latent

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
