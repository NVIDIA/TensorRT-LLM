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

A joint camera + LiDAR request (``extra_params['lidar']`` with ``'wsm'`` and ``'multiview'``, as
for the bidirectional pipeline) generates the camera videos and a LiDAR range clip together
(:meth:`Cosmos3SimAutoPipeline.forward_joint`): the LiDAR control and target are encoded once by
the LiDAR VAE; every chunk also holds the LiDAR sweeps up to its last camera frame's capture time
(sweep 0 with chunk 0, which is denoised unless the request gives it as a measured condition
sweep); one sampler state ``[camera | LiDAR]`` per chunk; the LiDAR rows join the rollout memory;
the LiDAR clip is decoded at the end.
"""

import dataclasses
import functools
import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import ExtraParamSchema
from tensorrt_llm._torch.visual_gen.pipeline_registry import register_pipeline
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantSchedule,
)
from tensorrt_llm._torch.visual_gen.utils import synchronize_media_prepare_status
from tensorrt_llm.logger import logger

from .defaults import COSMOS3_EXTRA_SPECS
from .guardrails import COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT, check_multiview_video_safety
from .lidar_inputs import (
    LIDAR_EXTRA_PARAM,
    Cosmos3JointRequest,
    require_joint_camera_request,
    require_joint_control_frame_ids,
    validate_lidar_extra_param,
)
from .lidar_vae import Cosmos3LidarVAE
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
    Cosmos3JointOutput,
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from .sim_auto import (
    Cosmos3SimAutoConfig,
    FixedStepSDESampler,
    causal_chunks,
    chunk_initial_noise,
    joint_causal_chunks,
)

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


def _check_condition_sweeps(count: int) -> None:
    """The first chunk holds one LiDAR sweep, so at most that sweep can be a measured one."""
    if count != 1:
        raise ValueError(
            "Cosmos3 Sim-Auto: lidar.num_conditional_sweeps must be 1 (the first chunk's "
            f"sweep), got {count}."
        )


def validate_sim_auto_lidar_extra_param(value: Any) -> None:
    """Check of ``extra_params["lidar"]`` for the causal checkpoint, before enqueue.

    Raises:
        ValueError: on a block :func:`validate_lidar_extra_param` refuses, or a measured
            condition of more than one sweep.
    """
    validate_lidar_extra_param(value)
    count = value.get("num_conditional_sweeps")
    if count is not None:
        _check_condition_sweeps(count)


@dataclasses.dataclass(frozen=True)
class SimAutoLidarItems:
    """The encoded LiDAR items of a joint causal rollout."""

    # float32 [1, C, S, h, w] LiDAR VAE latents of the HD-map control and of the target (a zero
    # range clip carrying the measured condition sweep, if any, as its first sweep).
    control: torch.Tensor
    target: torch.Tensor
    # Measured leading sweeps of the target: 0, or 1 (the first chunk's sweep).
    num_condition_sweeps: int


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
        if LIDAR_EXTRA_PARAM in specs:
            specs[LIDAR_EXTRA_PARAM] = specs[LIDAR_EXTRA_PARAM].model_copy(
                update={"validator": validate_sim_auto_lidar_extra_param}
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
            latent, _ = self._rollout(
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

    def build_joint_prompts(
        self, request: Cosmos3MultiviewRequest
    ) -> Tuple[Cosmos3MultiviewPrompts, List[List[int]], List[List[int]]]:
        """Per-camera captions of a joint request and their chat-template ids: as
        :meth:`build_prompts`, after the checkpoint's joint camera + LiDAR system prompt."""
        config = self.sim_auto
        if config.system_prompt_joint is None:
            raise ValueError(
                "Cosmos3 Sim-Auto: the checkpoint names no joint camera+LiDAR system prompt "
                "(cosmos3_nano_sim_auto.prompt.system_prompt_joint)."
            )
        prompts = build_per_view_prompts(
            [view.caption.strip() for view in request.views],
            request.camera_keys,
            caption_task=config.system_prompt_joint,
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
    def forward_joint(
        self,
        joint: Cosmos3JointRequest,
        *,
        use_guardrails: bool = COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM].default,
    ) -> Cosmos3JointOutput:
        """Generate the camera videos and the LiDAR clip of a joint request chunk by chunk.

        The guardrails screen the request as in :meth:`forward`; a blocked request returns no
        LiDAR clip.

        Raises:
            ValueError: on a request :meth:`forward` refuses, or a measured LiDAR condition of
                more than one sweep (the first chunk holds one sweep).
        """
        if not isinstance(joint, Cosmos3JointRequest):
            raise TypeError("Cosmos3SimAutoPipeline.forward_joint takes a Cosmos3JointRequest.")
        request, lidar_request = joint.camera, joint.lidar
        config = self.sim_auto
        require_joint_control_frame_ids(lidar_request.control)
        require_joint_camera_request(request)
        check_sim_auto_request(request, config)
        if lidar_request.condition is not None:
            _check_condition_sweeps(lidar_request.num_conditional_sweeps)
        lidar_fps = self.transformer.require_lidar_stream().fps
        if lidar_request.lidar_fps != lidar_fps:
            raise RuntimeError(
                f"Cosmos3 joint camera+LiDAR request was resolved for {lidar_request.lidar_fps} "
                f"LiDAR sweeps per second, but the checkpoint's LiDAR stream runs at {lidar_fps}."
            )
        projection = self.lidar_range_projection()
        use_guardrails = use_guardrails and not self.guardrails_disabled
        if use_guardrails and self._is_text_blocked(request):
            return Cosmos3JointOutput(
                output=PipelineOutput(),
                lidar=None,
                lidar_frame_ids=None,
                lidar_range_projection=projection,
            )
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
        # Refuse a clip whose sweeps do not fill the camera chunks before any media is read.
        self._joint_chunks(frames_per_view, lidar_request.num_lidar_sweeps, request.fps)

        prepare_error = None
        model_inputs = None
        try:
            _, cond_ids, _ = self.build_joint_prompts(request)
            control_pixels, target_pixels = self.prepare_view_media(request)
            lidar_inputs = self.load_lidar_inputs(lidar_request)
            if lidar_inputs.frame_ids is None:
                raise RuntimeError(
                    "Cosmos3 joint camera+LiDAR control yielded no source frame IDs."
                )
            control_x0 = self.encode_views(control_pixels)
            target_x0 = self.encode_views(target_pixels)
            del control_pixels, target_pixels
            lidar_control, lidar_target = self.encode_lidar_items(lidar_inputs)
            if lidar_target.shape[2] != lidar_request.num_lidar_sweeps:
                raise RuntimeError(
                    f"Cosmos3 LiDAR VAE encoded {lidar_target.shape[2]} latent sweeps, expected "
                    f"{lidar_request.num_lidar_sweeps}."
                )
            lidar = SimAutoLidarItems(
                control=lidar_control,
                target=lidar_target,
                num_condition_sweeps=Cosmos3LidarVAE.get_latent_num_frames(
                    lidar_inputs.num_condition_sweeps
                ),
            )
            lidar_frame_ids = lidar_inputs.frame_ids
            # Release the range clips (host memory) before denoising.
            del lidar_inputs
            model_inputs = (
                control_x0,
                target_x0,
                lidar,
                lidar_frame_ids,
                self._text_inputs(cond_ids),
            )
        except Exception as exc:
            prepare_error = exc
        try:
            synchronize_media_prepare_status(prepare_error)
        finally:
            prepare_error = None
        control_x0, target_x0, lidar, lidar_frame_ids, text = model_inputs
        del model_inputs

        timer.mark_denoise_start()
        try:
            latent, lidar_latent = self._rollout(
                request,
                control_x0,
                target_x0,
                text,
                view_ids=view_ids,
                num_views=num_views,
                frames_per_view=frames_per_view,
                latent_hw=(latent_h, latent_w),
                lidar=lidar,
            )
        finally:
            self.transformer.reset_cache()

        timer.mark_post_start()
        video, lidar_metric = self.decode_latents(
            latent,
            lambda value: self.decode_views(value, num_views, request.num_frames),
            extra_latents={"lidar": (lidar_latent, self.decode_lidar)},
        )
        if use_guardrails and self.rank == 0 and self.safety_checker is not None:
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                video = check_multiview_video_safety(video, num_views, self.safety_checker)
        timer.mark_end()
        output = timer.fill(PipelineOutput(video=video, frame_rate=request.fps))
        if video is None:
            lidar_metric = None
        return Cosmos3JointOutput(
            output=output,
            lidar=lidar_metric,
            lidar_frame_ids=None if video is None else lidar_frame_ids,
            lidar_range_projection=projection,
        )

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
        lidar: Optional[SimAutoLidarItems] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Generate every chunk.

        Returns the float32 camera latent ``[1, C, V*T, h, w]`` (camera-major; latent frame 0 of
        every camera is the encoded initial frame) and, with ``lidar``, the float32 LiDAR latent
        ``[1, C, S, h, w]`` (its measured condition sweep, if any, kept), else ``None``.

        A camera-only chunk draws its noise from the seed and its first latent frame; a joint
        chunk draws one flat ``[camera | LiDAR]`` state from the seed and its chunk index.
        """
        config = self.sim_auto
        transformer = self.transformer
        latent_h, latent_w = latent_hw
        Hp, Wp, _, _ = transformer._pad_to_patch_size(latent_h, latent_w)
        sampler = FixedStepSDESampler(config.sigmas, config.num_train_timesteps, self.device)
        latent = target_x0.float().clone()
        channels = latent.shape[1]
        lidar_latent = None
        lidar_sweeps_per_chunk = 0
        if lidar is None:
            chunks = causal_chunks(frames_per_view, config.frames_per_chunk)
        else:
            chunks = self._joint_chunks(frames_per_view, lidar.target.shape[2], request.fps)
            # Only the measured condition sweep is read before it is generated.
            lidar_latent = torch.zeros_like(lidar.target, dtype=torch.float32)
            condition = lidar.num_condition_sweeps
            lidar_latent[:, :, :condition] = lidar.target[:, :, :condition].float()
            lidar_sweeps_per_chunk = max(
                [chunk.lidar_num_sweeps for chunk in chunks[1:-1]], default=1
            )
        cache = transformer.begin_rolling(
            text.text_ids,
            text.text_mask,
            tokens_per_frame=Hp * Wp,
            timestep=torch.tensor([config.sigmas[0]], dtype=torch.float32, device=self.device),
            dtype=self.dtype,
            offload_context=self.offloader.context_if_requested,
            **({} if lidar is None else {"lidar_sweeps_per_chunk": lidar_sweeps_per_chunk}),
        )
        logger.info(
            f"Cosmos3 Sim-Auto: {num_views} cameras, {frames_per_view} latent frames"
            + ("" if lidar is None else f" and {lidar.target.shape[2]} LiDAR sweeps")
            + f" in {len(chunks)} chunks."
        )
        for chunk in chunks:
            segment = Cosmos3RollingSegment(
                start=chunk.start,
                num_frames=chunk.num_frames,
                lidar_start=chunk.lidar_start,
                lidar_sweeps=chunk.lidar_num_sweeps,
            )
            frames = [
                view * frames_per_view + frame
                for view in range(num_views)
                for frame in chunk.frames
            ]
            control = control_x0[:, :, frames].to(self.dtype)
            sweeps = list(chunk.sweeps)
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
                **({} if lidar is None else {"lidar_condition": lidar.num_condition_sweeps > 0}),
            )
            # Chunk 0's camera frames are the initial frames; its LiDAR sweep is generated
            # unless it is the measured condition sweep.
            camera_noisy = chunk.index > 0
            lidar_noisy = lidar is not None and chunk.lidar_start >= lidar.num_condition_sweeps
            if camera_noisy or lidar_noisy:
                denoise_inputs = dataclasses.replace(inputs, kv_destinations=None)
                camera_shape = (1, channels, num_views * chunk.num_frames, latent_h, latent_w)
                if lidar is None:
                    seed_index = chunk.start
                    x = chunk_initial_noise(request.seed, seed_index, camera_shape, self.device)
                else:
                    lidar_shape = (*lidar_latent.shape[:2], len(sweeps), *lidar_latent.shape[3:])
                    camera_numel = math.prod(camera_shape) if camera_noisy else 0
                    lidar_numel = math.prod(lidar_shape) if lidar_noisy else 0
                    seed_index = chunk.index
                    x = chunk_initial_noise(
                        request.seed, seed_index, (1, camera_numel + lidar_numel), self.device
                    )

                    def split(flat: torch.Tensor):
                        camera_part = (
                            flat[:, :camera_numel].view(camera_shape)
                            if camera_noisy
                            else latent[:, :, frames]
                        )
                        lidar_part = (
                            flat[:, camera_numel:].view(lidar_shape)
                            if lidar_noisy
                            else lidar_latent[:, :, sweeps]
                        )
                        return camera_part, lidar_part

                for step_index in range(sampler.num_steps):
                    if lidar is None:
                        velocity = self._chunk_velocity(
                            x,
                            sampler.timestep(step_index),
                            control,
                            denoise_inputs,
                            view_ids=view_ids,
                            fps=request.fps,
                            noisy=True,
                        ).video.float()
                    else:
                        camera_x, lidar_x = split(x)
                        result = self._chunk_velocity(
                            camera_x,
                            sampler.timestep(step_index),
                            control,
                            denoise_inputs,
                            view_ids=view_ids,
                            fps=request.fps,
                            noisy=camera_noisy,
                            lidar_control=lidar.control[:, :, sweeps],
                            lidar_target=lidar_x,
                            lidar_noisy=lidar_noisy,
                        )
                        parts = [result.video.float().reshape(1, -1)] if camera_noisy else []
                        if lidar_noisy:
                            parts.append(result.lidar.float().reshape(1, -1))
                        velocity = torch.cat(parts, dim=1)
                    x = sampler.step(
                        x, velocity, step_index, seed=request.seed, seed_index=seed_index
                    )
                if lidar is None:
                    latent[:, :, frames] = x
                else:
                    camera_x, lidar_x = split(x)
                    if camera_noisy:
                        latent[:, :, frames] = camera_x
                    if lidar_noisy:
                        lidar_latent[:, :, sweeps] = lidar_x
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
                    **(
                        {}
                        if lidar is None
                        else {
                            "lidar_control": lidar.control[:, :, sweeps],
                            "lidar_target": lidar_latent[:, :, sweeps],
                            "lidar_noisy": False,
                        }
                    ),
                )
                cache.commit(segment)
        return latent, lidar_latent

    def _joint_chunks(self, frames_per_view: int, num_sweeps: int, fps: float):
        """The chunks of a joint rollout of ``frames_per_view`` latent frames per camera at
        ``fps`` and ``num_sweeps`` LiDAR latent sweeps."""
        transformer = self.transformer
        return joint_causal_chunks(
            frames_per_view,
            num_sweeps,
            self.sim_auto.frames_per_chunk,
            camera_seconds_per_frame=transformer.temporal_compression_factor / float(fps),
            lidar_seconds_per_frame=transformer.require_lidar_stream().seconds_per_frame,
        )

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
        lidar_control: Optional[torch.Tensor] = None,
        lidar_target: Optional[torch.Tensor] = None,
        lidar_noisy: bool = False,
    ):
        """One forward on a chunk's camera target ``x`` ``[1, C, V*n, h, w]`` (all frames noisy
        with ``noisy``, else all clean) and, in a joint rollout, its LiDAR control and target
        ``[1, C, m, h, w]`` (all sweeps noisy with ``lidar_noisy``, else all clean).

        Returns the transformer output: ``video`` the camera velocity, ``lidar`` the LiDAR
        target velocity (joint rollouts).
        """
        raw = torch.tensor([raw_timestep], dtype=torch.float32, device=self.device)
        noisy_frame_mask = None
        if not noisy:
            noisy_frame_mask = torch.zeros(
                1, 1, x.shape[2], 1, 1, device=self.device, dtype=self.dtype
            )
        lidar_kwargs = {}
        if lidar_target is not None:
            lidar_kwargs = dict(
                lidar_latents=torch.stack([lidar_control, lidar_target]).to(self.dtype),
                lidar_num_condition_sweeps=0 if lidar_noisy else lidar_target.shape[2],
            )
        return self.transformer(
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
            **lidar_kwargs,
        )
