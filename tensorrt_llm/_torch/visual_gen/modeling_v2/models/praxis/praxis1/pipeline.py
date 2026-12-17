# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 functional target: the BF16 DiT, the Wan2.2 VAE and the Qwen3.5 text encoder on one GPU.

One request is one policy call, the first call of an episode of its own that draws its noise from the
request's seed; the pipeline's ``action_policy_spec`` declares its cameras and its state and action
layouts. The observation rides in ``extra_params``: ``images`` maps each camera view to a
``[T, H, W, 3]`` frame stack (oldest first, the current frame last), and ``state`` stacks the robot
state rows. The result is ``action [1, rows, D]`` in float32: per arm the target position, the
row-major rotation matrix and the grip, one row per command. ``extras["commands"]`` holds the same
commands as the rig's dicts, and ``return_video`` adds the predicted video. The episode logic that
carries context from one call to the next is in :mod:`..policy.episode`.
"""

import contextlib
import functools
import os
import time
from collections.abc import Generator, Iterator, Mapping
from typing import Any, Dict, Optional, cast

import numpy as np
import torch

from tensorrt_llm._torch.autotuner import autotune
from tensorrt_llm.logger import logger

from .....action_policy import IMAGES_PARAM, ActionPolicySpec, action_observation_param_specs
from .....output import CudaPhaseTimer, PipelineOutput
from .....pipeline import BasePipeline, ExtraParamSchema
from .....pipeline_registry import PipelineComponent, register_pipeline
from ..checkpoint import (
    DOWNLOAD_PATTERNS,
    PRAXIS_CONFIG_TYPE,
    PRAXIS_HF_IDS,
    LazyWeights,
    read_praxis_config,
)
from ..components.layers import MoEFeedForward
from ..components.text_encoder import PraxisTextEncoder
from ..components.transformer import PraxisTransformer
from ..components.vae import PraxisVae
from ..config import PraxisArchConfig
from ..pipeline_registry import route
from ..policy import rig_droid, rig_yam
from ..policy.episode import PraxisEpisode, PraxisPolicy, dit_velocity
from ..policy.request import (
    PASSTHROUGH_KEYS,
    ObservationError,
    commands_to_actions,
    missing_request_inputs,
    observation_from_request,
)
from ..policy.sampler import SamplerSettings
from ..policy.settings import RIGS, PolicyLayout, praxis_settings, sampler_settings

DEFAULT_TEXT_ENCODER_PATH = "Qwen/Qwen3.5-2B"
# The Diffusers copy of the Wan2.2 VAE; only its ``vae`` folder is downloaded.
DEFAULT_VAE_PATH = "Wan-AI/Wan2.2-TI2V-5B-Diffusers/vae"


class PraxisRequestError(ObservationError):
    """A request the policy cannot run, such as one with two prompts or no camera view."""


class _TimerMarks:
    """The denoising-loop boundaries of an episode call, recorded on a request's ``CudaPhaseTimer``."""

    def __init__(self, timer: CudaPhaseTimer) -> None:
        self._timer = timer

    def denoise_start(self) -> None:
        self._timer.mark_denoise_start()

    def post_start(self) -> None:
        self._timer.mark_post_start()


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Create floating-point tensors in ``dtype``; under the loader's MetaInitMode the DiT cannot be cast."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _local_path(path: str) -> str:
    """A local directory, or a Hugging Face repo (``owner/repo[/subfolder]``) downloaded to one."""
    if os.path.exists(path):
        return path
    from tensorrt_llm.llmapi.utils import download_hf_model

    return str(download_hf_model(path))


@register_pipeline(
    "Praxis1Pipeline",
    hf_ids=list(PRAXIS_HF_IDS),
    defaults={
        "text_encoder_path": DEFAULT_TEXT_ENCODER_PATH,
        "vae_path": DEFAULT_VAE_PATH,
    },
    download_patterns=list(DOWNLOAD_PATTERNS),
    doc="Runway Praxis-1 video-action robot policy (DROID single-arm and YAM bimanual).",
    config_types=[PRAXIS_CONFIG_TYPE],
    router=route,
)
class Praxis1Pipeline(BasePipeline):
    """BF16 Praxis-1 on one GPU; attention and MoE pick their kernels per SM."""

    def _init_transformer(self) -> None:
        checkpoint_dir = self.config._name_or_path
        self.praxis_config = read_praxis_config(checkpoint_dir)
        self.settings = praxis_settings(self.praxis_config)
        self.layout = PolicyLayout.from_config(self.praxis_config)
        self.arch = PraxisArchConfig.from_model_config(self.praxis_config["model_config"])
        with _default_dtype(torch.bfloat16):
            self.transformer = PraxisTransformer(self.arch)
        self.policy: Optional[PraxisPolicy] = None

    @property
    def embodiment(self) -> str:
        return self.settings.embodiment

    # ------------------------------------------------------------------ loading

    def load_transformer_weights(self, checkpoint_dir: str) -> Mapping[str, torch.Tensor]:
        return LazyWeights(checkpoint_dir)

    def load_weights(self, weights: Mapping[str, torch.Tensor]) -> None:
        """Copy the checkpoint into the DiT one tensor at a time; every key must match."""
        targets = self.transformer.state_dict()
        missing = sorted(set(targets) - set(weights))
        unexpected = sorted(set(weights) - set(targets))
        if missing or unexpected:
            raise ValueError(
                f"Praxis-1 checkpoint does not match the model: missing {missing[:8]} "
                f"({len(missing)}), unexpected {unexpected[:8]} ({len(unexpected)})"
            )
        for key, target in targets.items():
            source = weights[key]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(
                    f"Praxis-1 weight {key}: checkpoint {tuple(source.shape)} {source.dtype}, "
                    f"model {tuple(target.shape)} {target.dtype}"
                )
            target.copy_(source)

    def post_load_weights(self) -> None:
        """Pack the MoE expert banks for this GPU's kernel; the checkpoint-layout banks are freed."""
        super().post_load_weights()
        impls = {
            getattr(module.impl, "value", module.impl)
            for module in self.transformer.modules()
            if isinstance(module, MoEFeedForward)
        }
        logger.info(f"Praxis-1: routed experts run on {', '.join(sorted(map(str, impls)))}")

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
        **kwargs,
    ) -> None:
        skip = {str(getattr(c, "value", c)) for c in (skip_components or [])}
        attrs = self.pipeline_config.extra_attrs
        if PipelineComponent.TEXT_ENCODER.value not in skip:
            path = _local_path(attrs.get("text_encoder_path", DEFAULT_TEXT_ENCODER_PATH))
            logger.info(f"Praxis-1: loading the text encoder from {path}")
            self.text_encoder = PraxisTextEncoder.from_pretrained(path, device=device)
        if PipelineComponent.VAE.value not in skip:
            path = _local_path(attrs.get("vae_path", DEFAULT_VAE_PATH))
            logger.info(f"Praxis-1: loading the VAE from {path}")
            self.vae = PraxisVae.from_pretrained(path, device=device)
        if self.text_encoder is not None and self.vae is not None:
            self.policy = PraxisPolicy(
                layout=self.layout,
                encode_video=self.vae.encode,
                encode_text=self.text_encoder.encode,
                velocity=functools.partial(dit_velocity, self.transformer),
                device=device,
                decode_video=self.vae.decode,
            )

    def torch_compile(self) -> None:
        """Keep the DiT eager; its window attention compiles FlexAttention on its own."""
        logger.info("Praxis-1: torch.compile is not supported yet; the DiT runs eagerly")

    def warmup(self) -> None:
        """Run a synthetic first call and a later call before serving.

        Both window layouts compile their attention kernels, and with ``enable_autotune`` the MoE
        kernels pick their tactics for the two layouts, as the base warmup does for other pipelines.
        """
        if self.policy is None:
            logger.info("Praxis-1: warmup skipped; the text encoder or the VAE was not loaded")
            return
        rig = rig_yam if self.embodiment == "bimanual" else rig_droid
        episode = self._new_episode(self.settings.seed)
        sampler = sampler_settings(self.settings)
        tune = self.pipeline_config.torch_compile.enable_autotune
        tuning = (
            autotune(
                cache_path=os.environ.get("TLLM_AUTOTUNER_CACHE_PATH"),
                skip_dynamic_tuning_buckets=True,
            )
            if tune
            else contextlib.nullcontext()
        )
        start = time.perf_counter()
        with tuning:
            for step, stack in ((0, 1), (1, 25)):
                episode.step(rig.warmup_obs(step=step, stack=stack), sampler)
        logger.info(
            "Praxis-1: warmed up the first-call and later-call windows"
            f"{' and tuned the MoE kernels' if tune else ''} in {time.perf_counter() - start:.1f}s"
        )

    # ------------------------------------------------------------------ request schema

    @property
    def default_generation_params(self) -> dict:
        return {
            "num_inference_steps": self.settings.num_steps,
            "guidance_scale": self.settings.cfg_video_scale,
        }

    @property
    def action_policy_spec(self) -> ActionPolicySpec:
        """Cameras, state rows and command rows of this checkpoint's rig."""
        rig = RIGS[self.embodiment]
        return ActionPolicySpec(
            policy_family=PRAXIS_CONFIG_TYPE,
            camera_keys=list(rig.image_keys),
            state_dim=rig.state_dim,
            state_layout=rig.state_layout,
            action_horizon=self.settings.chunk_size,
            action_dim=rig.command_dim,
            action_layout=rig.command_layout,
            predicted_video=True,
        )

    @property
    def extra_param_specs(self) -> Dict[str, ExtraParamSchema]:
        specs = action_observation_param_specs(self.action_policy_spec)
        images = specs[IMAGES_PARAM]
        specs[IMAGES_PARAM] = images.model_copy(
            update={
                "description": f"{images.description} A call is the first call of an "
                "episode, so it reads the current frame of each view: the last of its stack."
            }
        )
        specs.update(self._praxis_param_specs())
        return specs

    def _praxis_param_specs(self) -> Dict[str, ExtraParamSchema]:
        specs = {
            "guidance_scale_action": ExtraParamSchema(
                type="float",
                default=self.settings.cfg_scale,
                description="Text guidance of the actions; 1.0 turns it off.",
            ),
        }
        if self.embodiment != "bimanual":
            # Inputs of the DROID rig only: the YAM rig reads poses in its own world frame.
            specs["descriptor"] = ExtraParamSchema(
                type="str", description="Rig descriptor naming the pose frame of the commands."
            )
            specs["robot_state.q"] = ExtraParamSchema(
                type="array", description="Joint positions, checked against the pose."
            )
        return specs

    def classify_request_failure(self, exc: BaseException) -> Optional[str]:
        """Observations the policy refuses are the client's errors."""
        if isinstance(exc, ObservationError):
            return "client"
        return None

    # ------------------------------------------------------------------ inference

    def _new_episode(self, seed: int) -> PraxisEpisode:
        return self.policy.episode(
            seed=seed,
            max_context_chunks=self.settings.max_context_chunks,
            exec_horizon=self.settings.chunk_size,
        )

    def _check_negative_prompt(self, params: Any) -> None:
        """Refuse a negative prompt: the unguided pass always uses the checkpoint's blank caption."""
        negative = (params.negative_prompt or "").strip()
        if negative and negative != self.layout.blank_caption.strip():
            raise PraxisRequestError(
                "Praxis-1 takes no negative_prompt: its unguided pass uses the checkpoint's blank "
                "caption"
            )

    def _sampler(self, params: Any, extra: Mapping[str, Any]) -> SamplerSettings:
        """The sampler recipe of a call; a recipe it refuses is the client's error."""
        try:
            return sampler_settings(
                self.settings,
                num_steps=params.num_inference_steps,
                guidance_scale=params.guidance_scale,
                guidance_scale_action=extra.get("guidance_scale_action"),
            )
        except (TypeError, ValueError) as error:
            raise PraxisRequestError(
                f"Praxis-1 cannot sample with these settings: {error}"
            ) from error

    def _require_policy(self) -> None:
        if self.policy is None:
            raise RuntimeError("Praxis-1 needs its text encoder and VAE; they were not loaded")

    def _episode(self, params: Any) -> PraxisEpisode:
        """A new episode for the call, drawing its noise from the call's seed."""
        seed = params.seed if params.seed is not None else self.settings.seed
        return self._new_episode(int(seed))

    def infer(self, req: Any) -> PipelineOutput:
        self._require_policy()
        params = req.params
        extra = dict(params.extra_params or {})
        prompts = list(req.prompt or [""])
        if len(prompts) != 1:
            raise PraxisRequestError(f"Praxis-1 takes one prompt per call, got {len(prompts)}")

        request_observation: dict[str, Any] = {
            "images": extra.get("images") or {},
            "prompt": prompts[0],
        }
        if extra.get("state") is not None:
            request_observation["state"] = extra["state"]
        for key in PASSTHROUGH_KEYS:
            if extra.get(key) is not None:
                request_observation[key] = extra[key]
        missing = missing_request_inputs(
            observation=request_observation, embodiment=self.embodiment
        )
        if missing:
            raise PraxisRequestError(f"Praxis-1 request is missing: {', '.join(missing)}")
        observation = observation_from_request(
            observation=request_observation, embodiment=self.embodiment
        )

        self._check_negative_prompt(params)
        sampler = self._sampler(params, extra)
        episode = self._episode(params)

        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        # The profiler's windows follow the sampler's Euler updates. It is a generator, typed
        # as an Iterator: closing it ends an open window when the call fails partway.
        profiled = cast(
            Generator[tuple[int, Any], None, None],
            self._profile_denoise_steps(range(sampler.num_steps)),
        )
        try:
            # The episode moves on only if the whole call succeeds, the optional video and the
            # timings included.
            with episode.call():
                return_video = bool(extra.get("return_video"))
                result = episode.run(
                    observation,
                    sampler,
                    steps=(step for step, _ in profiled),
                    marks=_TimerMarks(timer),
                    need_video=return_video,
                )
                video = None
                if return_video:
                    frames = episode.decode_video(result)
                    video = frames.permute(0, 2, 3, 1)[None].cpu()
                actions = commands_to_actions(commands=result.commands, embodiment=self.embodiment)
                output = PipelineOutput(
                    action=torch.from_numpy(np.ascontiguousarray(actions, dtype=np.float32))[None],
                    video=video,
                    frame_rate=self.layout.fps if video is not None else None,
                    extras={"commands": result.commands},
                )
                timer.mark_end()
                output = timer.fill(output)
        finally:
            profiled.close()
        return output
