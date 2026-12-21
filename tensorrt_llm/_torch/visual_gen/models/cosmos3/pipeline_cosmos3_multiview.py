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
"""Cosmos3 multiview (camera-rig) pipeline.

Loads the multiview transformer after validating the checkpoint's multiview attention policy
and the safetensors shard layout of its weight files, then generates RGB videos from
per-camera captions and, for transfer, WSM control videos on every camera
(``extra_params["multiview"]``, see ``multiview_request``). A request carries any non-empty
set of distinct cameras of the checkpoint rig, in any order.

Generation, per request:

* per-camera captions and the shared negative caption (``multiview_inputs``); with controls
  the captions carry the control sentence and the multiview system prompt; without controls
  they carry no control sentence, and the system turn follows the checkpoint's
  ``vlm_config.use_system_prompt``;
* per-camera pixels: cover resize and center crop, padded to the frame count by repeating the
  last frame; the image2video target is the camera's first frame repeated, the video2video
  target its first five frames, the text2video target a mid-gray canvas;
* per-camera VAE encode of the control video (when given) and of the target video;
* one host NumPy noise draw over the camera-major target latent; the control latent (when
  given) is conditioned on every frame, starts clean and draws no noise; conditioned target
  latent frames (frame 0 for image2video, frames 0 and 1 for video2video) start from the clean
  latent;
* flow UniPC on the float32 flat state ``[control | target]`` (``[target]`` without
  controls); each step evaluates the conditional and the unconditional caption separately and
  combines ``u + g * (c - u)``; conditioned frames get zero velocity;
* per-camera VAE decode; the output video is every camera's frames concatenated along time
  in request order, ``[1, V * T, H, W, 3]`` uint8.

A joint camera + LiDAR request (``extra_params["lidar"]`` with ``"wsm"`` and ``"multiview"``,
see ``lidar_inputs``) returns the camera videos and the LiDAR range view (``lidar`` output
field). :meth:`Cosmos3MultiviewPipeline.forward_joint` takes the resolved request and generates
the camera videos and a LiDAR range clip together, with or without CUDA graphs, on one GPU or
with the CFG and Ulysses parallelism of a camera-only request:

* the joint captions (``lidar_joint.build_joint_lidar_prompts``);
* the camera items as above (with controls), then two LiDAR items: the HD-map control and the
  target, a zero range clip with the measured prefix (if any) in its first sweeps, each encoded
  by the LiDAR VAE; one host NumPy noise draw per LiDAR item seeded per item;
* one flow UniPC sampler on the flat state ``[camera control | camera target | LiDAR control |
  LiDAR target]``; one transformer call per caption branch predicts both streams, and the
  guidance ``u + g * (c - u)`` runs over the whole vector; the LiDAR control and the clean
  prefix sweeps get zero velocity;
* camera decode as above, LiDAR VAE decode of the target, both on the decoding ranks only; the
  guardrails screen the captions and the camera videos as for a camera-only request.

The LiDAR inputs are bytes (the file contents, identified by their format, never a path); the
control must record (range-map tar archive) or imply (safetensors) a source frame ID per sweep.
The ``lidar`` output holds the range view of the decoded clip (``lidar_output``).
"""

import dataclasses
import functools
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoTokenizer

from tensorrt_llm._torch.visual_gen.checkpoints.weight_loader import WeightLoader
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.models.wan.vae_loader import load_wan_vae
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, ExtraParamSchema
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.utils import (
    classify_worker_error,
    synchronize_media_prepare_status,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.media.decoding import video_stream_info

from .defaults import COSMOS3_EXTRA_SPECS, COSMOS3_T2I_SYSTEM_PROMPT
from .guardrails import (
    COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT,
    COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
    agree_guardrails_disabled,
    check_multiview_video_safety,
    guardrail_offload_components,
    guardrails_disabled,
    is_text_blocked,
    load_safety_checker,
)
from .lidar_inputs import (
    LIDAR_EXTRA_PARAM,
    WSM_EXTRA_PARAM,
    Cosmos3JointRequest,
    Cosmos3LidarInputs,
    Cosmos3LidarRequest,
    LidarRangeProjection,
    load_joint_lidar_inputs,
    require_joint_camera_request,
    require_joint_control_frame_ids,
    resolve_joint_lidar_request,
    validate_lidar_extra_param,
    validate_wsm_extra_param,
)
from .lidar_joint import build_joint_lidar_prompts, lidar_condition_mask, lidar_initial_state
from .lidar_output import lidar_range_view_tensors
from .lidar_vae import Cosmos3LidarVAE
from .multiview import Cosmos3MultiviewAttentionPolicy, load_multiview_attention_policy
from .multiview_cuda_graph import Cosmos3MultiviewCUDAGraphRunner
from .multiview_inputs import (
    SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
    Cosmos3MultiviewPrompts,
    MultiviewHostInputs,
    build_per_view_prompts,
    camera_major_frames,
    flow_unipc_schedule,
    multiview_initial_noise,
    multiview_latent_shape,
    rig_view_ids,
    tokenize_per_view_prompts,
)
from .multiview_request import (
    CAMERA_DECODE_BATCH_FRAMES,
    DEFAULT_FLOW_SHIFT,
    MAX_CAMERA_RESIZE_PIXELS,
    MAX_CAMERA_VIDEO_PIXELS,
    MAX_CAPTION_TOKENS,
    MULTIVIEW_EXTRA_PARAM,
    SUPPORTED_FPS,
    Cosmos3MultiviewRequest,
    caption_system_prompt,
    check_caption_tokens,
    check_cover_resize_budget,
    frames_to_uint8,
    load_view_media,
    max_token_bytes,
    multiview_resolution,
    normalize_levels,
    pad_view_frames,
    prepare_view_pixels,
    resolve_multiview_request,
    round_up_num_frames,
    validate_multiview_extra_param,
)
from .multiview_sampler import FlowUniPCMultistepSampler
from .transformer_cosmos3 import (
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    Cosmos3VFMTransformer,
    resolve_arch_recipe,
)

# Control hint of the released RGB transfer checkpoints.
CONTROL_HINT_NAMES = ("wsm",)


class MultiviewTextInputs(NamedTuple):
    """Model text input of one caption branch, one row per camera caption."""

    text_ids: torch.Tensor
    """``[V, S]`` caption ids, right-padded."""

    text_mask: torch.Tensor
    """``[V, S]`` 0/1 mask of the real tokens."""

    caption_lens: Tuple[int, ...]
    """The real tokens of each row, on the host."""


@dataclasses.dataclass(frozen=True)
class Cosmos3LidarDenoiseLayout:
    """The LiDAR items of a joint sampler state, which follow the camera items."""

    # [1, C, S, h, w] latent shape of every LiDAR item.
    item_shape: Tuple[int, ...]
    # Controls, then the target.
    num_items: int
    # Clean leading sweeps of the target.
    num_condition_sweeps: int
    # [1, 1, S, 1, 1] 0/1 in the transformer dtype: 1 on the target sweeps being denoised.
    noisy_sweeps: torch.Tensor

    @property
    def item_numel(self) -> int:
        return math.prod(self.item_shape)


@dataclasses.dataclass(frozen=True)
class Cosmos3JointOutput:
    """Result of a joint camera + LiDAR generation.

    The LiDAR fields are ``None`` when the guardrails blocked the request (``output`` is then
    empty or carries no video) and on a rank that does not decode (``output`` carries no video).
    """

    # Camera videos, as for a camera-only request.
    output: PipelineOutput
    # float32 [1, 3, S, H, W] LiDAR VAE decode of the target: range in metres, unit intensity,
    # validity {0, 1}.
    lidar: Optional[torch.Tensor]
    # int64 [S] source camera-frame IDs of the sweeps: recorded by a .tar control, synthesized
    # for a .safetensors control.
    lidar_frame_ids: Optional[torch.Tensor]
    # Range-view canvas, metric span and validity cut of the checkpoint's LiDAR VAE.
    lidar_range_projection: LidarRangeProjection

    def _require_lidar(self) -> torch.Tensor:
        if self.lidar is None:
            raise RuntimeError(
                "Cosmos3 joint output carries no LiDAR clip: the request was blocked, or this "
                "rank does not decode."
            )
        return self.lidar

    def lidar_range_view(self) -> Dict[str, torch.Tensor]:
        """The saved range view of :attr:`lidar` (see ``lidar_output``), as CPU tensors."""
        # Post-processed on the host, where the reference saves the decoded clip from.
        return lidar_range_view_tensors(
            self._require_lidar().cpu(), self.lidar_range_projection, self.lidar_frame_ids
        )

    def pipeline_output(self) -> PipelineOutput:
        """:attr:`output` with its ``lidar`` field: the :meth:`lidar_range_view` tensors, each
        with a leading batch axis of 1 (like the video). ``lidar`` stays ``None`` when this
        output carries no LiDAR clip."""
        if self.lidar is None:
            return self.output
        lidar = {name: tensor.unsqueeze(0) for name, tensor in self.lidar_range_view().items()}
        return dataclasses.replace(self.output, lidar=lidar)


USE_GUARDRAILS_EXTRA_PARAM = "use_guardrails"

# Same manifests and index names that WeightLoader uses to locate component weight files.
_PIPELINE_MANIFESTS = ("model_index.json", "modular_model_index.json")
_SAFETENSORS_INDEX_NAMES = (
    "diffusion_pytorch_model.safetensors.index.json",
    "model.safetensors.index.json",
)


def validate_safetensors_shard_layout(weight_dir: Union[str, Path]) -> None:
    """Check the safetensors shard layout of ``weight_dir`` from file headers only.

    The weight files are the ones ``WeightLoader`` would read; there must be at least one and
    all must be ``.safetensors``. Every tensor name must appear in exactly one weight file.
    When a safetensors index exists, every shard it names must exist and hold exactly the
    tensor names the index assigns to it.

    Raises:
        ValueError: on no weight files, a non-``.safetensors`` weight file, a tensor name
            stored in more than one file, a missing shard, or a shard whose tensor names
            differ from the index.
    """
    weight_dir = Path(weight_dir)
    index_path = next(
        (weight_dir / name for name in _SAFETENSORS_INDEX_NAMES if (weight_dir / name).exists()),
        None,
    )
    weight_files = [Path(f) for f in WeightLoader()._find_weight_files(weight_dir)]
    if not weight_files:
        raise ValueError(f"No weight files found in {weight_dir}")
    non_safetensors = sorted(str(f) for f in weight_files if f.suffix != ".safetensors")
    if non_safetensors:
        raise ValueError(
            "Cosmos3 multiview checkpoints must store weights as .safetensors; found "
            f"{non_safetensors}."
        )

    if index_path is not None:
        for weight_file in weight_files:
            if not weight_file.is_file():
                raise ValueError(
                    f"Shard {weight_file.name!r} listed in {index_path} does not exist."
                )

    owner: Dict[str, Path] = {}
    keys_by_file: Dict[Path, Set[str]] = {}
    for weight_file in weight_files:
        with safe_open(str(weight_file), framework="pt") as f:
            keys = set(f.keys())
        keys_by_file[weight_file] = keys
        for key in sorted(keys):
            if key in owner:
                raise ValueError(
                    f"Tensor {key!r} is stored in both {owner[key]} and {weight_file}; "
                    "each tensor must appear in exactly one weight file."
                )
            owner[key] = weight_file

    if index_path is None:
        return
    with open(index_path) as f:
        weight_map = json.load(f).get("weight_map", {})
    expected_by_file: Dict[Path, Set[str]] = {}
    for key, filename in weight_map.items():
        expected_by_file.setdefault(weight_dir / filename, set()).add(key)
    for weight_file, keys in keys_by_file.items():
        expected = expected_by_file.get(weight_file, set())
        if keys != expected:
            unlisted = sorted(keys - expected)
            absent = sorted(expected - keys)
            raise ValueError(
                f"Shard {weight_file} does not match {index_path}: tensors stored but assigned "
                f"elsewhere by the index: {unlisted}; tensors the index assigns to it but "
                f"missing: {absent}."
            )


@register_pipeline(
    "Cosmos3MultiviewPipeline",
    hf_ids=["nvidia/Cosmos3-Nano-Transfer-Auto"],
    # enable_torch_compile: torch.compile the transformer blocks when torch_compile_config.enable
    # is also on (opt-in; the pipeline runs eager otherwise).
    defaults={"enable_torch_compile": False},
    doc="Cosmos3 multiview (camera-rig) world models.",
)
class Cosmos3MultiviewPipeline(BasePipeline):
    def __init__(self, pipeline_config) -> None:
        recipe = resolve_arch_recipe(pipeline_config.primary_pretrained_config)
        if not recipe.multiview:
            raise ValueError(
                "Cosmos3MultiviewPipeline requires a transformer config with backbone_type="
                f"{COSMOS3_MULTIVIEW_BACKBONE_TYPE!r}, got the {recipe.name!r} recipe."
            )
        if pipeline_config.cache_backend is not None:
            raise NotImplementedError(
                f"Cache acceleration ({pipeline_config.cache_backend}) is not supported for "
                "Cosmos3MultiviewPipeline (multi-camera Cosmos3, e.g. "
                "nvidia/Cosmos3-Nano-Transfer-Auto). Remove the cache config."
            )
        parallel = getattr(pipeline_config, "parallel", None)
        parallel_vae_size = getattr(parallel, "parallel_vae_size", 1)
        if parallel_vae_size > 1:
            raise NotImplementedError(
                f"Parallel VAE (parallel_vae_size={parallel_vae_size}) is not supported for "
                "Cosmos3MultiviewPipeline (multi-camera Cosmos3, e.g. "
                "nvidia/Cosmos3-Nano-Transfer-Auto). Set parallel_config.parallel_vae_size to 1."
            )
        # Read from the checkpoint's root config.json by load_multiview_attention, which
        # must run before any weights are loaded.
        self.multiview_attention: Optional[Cosmos3MultiviewAttentionPolicy] = None
        # Set by load_standard_components; the LiDAR VAE and its range projection only for a
        # checkpoint whose transformer declares the LiDAR stream.
        self.checkpoint_dir: Optional[str] = None
        self.lidar_vae: Optional[Cosmos3LidarVAE] = None
        self._lidar_range_projection: Optional[LidarRangeProjection] = None
        super().__init__(pipeline_config)
        # Set by load_standard_components: the environment opt-out read at load time, and
        # the safety checker (rank 0 only, None when the guardrails are disabled).
        self.guardrails_disabled = False
        self.safety_checker: Optional[Any] = None
        # The root config.json ``vlm_config.use_system_prompt``, read by
        # load_standard_components: the system turn of captions without controls.
        self.vlm_use_system_prompt: Optional[bool] = None
        # The checkpoint directory whose text_tokenizer load_standard_components loaded; the
        # extra-param spec validator counts caption tokens with it on the coordinator.
        self.tokenizer_checkpoint: Optional[str] = None
        # max_token_bytes of the loaded tokenizer: the byte bound of the worker's caption check.
        self.tokenizer_max_token_bytes: Optional[int] = None

    def _init_transformer(self) -> None:
        logger.info("Initializing Cosmos3VFMTransformer (multiview)")
        model_config = self.pipeline_config.model_configs["transformer"]
        self.transformer = Cosmos3VFMTransformer(model_config)

    def _setup_cuda_graphs(self) -> None:
        """Wrap the transformer with ``Cosmos3MultiviewCUDAGraphRunner``.

        Same as the base setup for the one transformer component, with the multiview runner:
        it returns the forward's ``TransformerOutput`` and bounds the graphs and the device
        constants they read (see ``Cosmos3MultiviewCUDAGraphRunner``).

        Refuses the FLASHINFER attention backend: FlashInfer runs its batched prefill for
        batched calls (the cross-view attention groups) and for every call on SM10x, and
        caches that prefill's plan per CUDA stream, so the warmup's plans are not found on
        the capture stream.

        Refuses CFG parallelism (``cfg_size == 2``): each CFG rank captures graphs for its own
        caption branch on its own, with nothing that keeps the ranks' captures in step, so a
        capture failure on one rank leaves the other waiting in the CFG all-gather. Ulysses
        parallelism without CFG parallelism is allowed.
        """
        if not self.pipeline_config.cuda_graph.enable:
            return
        if self.offloader.stages():
            raise NotImplementedError(
                "CUDA graphs are not supported with visual generation offloading yet. "
                "Disable either cuda_graph_config.enable or cpu_offload_config.enable."
            )
        vgm = getattr(self.pipeline_config, "visual_gen_mapping", None)
        cfg_size = getattr(vgm, "cfg_size", 1)
        if cfg_size == 2:
            raise NotImplementedError(
                "Cosmos3 multiview CUDA graphs do not support CFG parallelism (cfg_size=2). "
                "Set parallel_config.cfg_size to 1 or disable cuda_graph_config.enable."
            )
        if any(
            getattr(module, "attn_backend", None) == "FLASHINFER"
            for module in self.transformer.modules()
        ):
            raise NotImplementedError(
                "Cosmos3 multiview CUDA graphs do not support the FLASHINFER attention "
                "backend. Use attention backend FA4 or CUDNN with cuda_graph_config.enable "
                "(CUDA graphs are experimental), or disable cuda_graph_config.enable to use "
                "FLASHINFER."
            )
        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=self.transformer
        )
        self.transformer.register_cuda_graph_extra_key_fns(runner)
        compiled = self.pipeline_config.torch_compile.enable and bool(
            self.pipeline_config.extra_attrs.get("enable_torch_compile", False)
        )
        compile_note = " (with torch.compile)" if compiled else ""
        logger.info(f"CUDA graph runner: wrapping transformer.forward (multiview){compile_note}")
        self.transformer.forward = runner.wrap(self.transformer.forward)
        self._cuda_graph_runners[PipelineComponent.TRANSFORMER.value] = runner

    def torch_compile(self) -> None:
        """Compile only when the ``enable_torch_compile`` pipeline_config key is true.

        The loader calls this when ``torch_compile_config.enable`` is on. This pipeline runs
        eager unless ``pipeline_config: {enable_torch_compile: true}`` is also set; then it
        compiles the transformer blocks as the base pipeline does.
        """
        if not self.pipeline_config.extra_attrs.get("enable_torch_compile", False):
            logger.info(
                "Cosmos3MultiviewPipeline runs eager by default; set pipeline_config "
                "enable_torch_compile: true (with torch_compile_config.enable: true) to "
                "torch.compile it."
            )
            return
        super().torch_compile()

    def load_multiview_attention(self, checkpoint_dir: str) -> None:
        """Validate the root ``config.json`` attention policy of ``checkpoint_dir``.

        The policy is installed on every transformer instance the pipeline loads weights into,
        including the BF16 Linear instance built for ``quant_config.ignore_steps``.

        Raises:
            FileNotFoundError: if the checkpoint has no root ``config.json``.
            ValueError: if the policy is malformed or unsupported.
        """
        policy = load_multiview_attention_policy(checkpoint_dir, self.transformer.multiview_rig)
        self.multiview_attention = policy
        for _, model in self.transformer_quant_models("transformer"):
            model.multiview_attention = policy
        logger.info(f"Cosmos3 multiview attention policy: {policy}")

    def load_transformer_weights(self, checkpoint_dir: str) -> dict:
        # Validate the policy, then the shard layout, before any weight file is read.
        self.load_multiview_attention(checkpoint_dir)
        checkpoint_path = Path(checkpoint_dir)
        is_pipeline = any((checkpoint_path / name).exists() for name in _PIPELINE_MANIFESTS)
        for component in self.transformer_components:
            weight_dir = checkpoint_path / component if is_pipeline else checkpoint_path
            validate_safetensors_shard_layout(weight_dir)
        return super().load_transformer_weights(checkpoint_dir)

    def _require_multiview_attention(self, action: str) -> None:
        if self.multiview_attention is None:
            raise RuntimeError(
                f"Cosmos3MultiviewPipeline cannot {action} before the checkpoint's root "
                "config.json attention policy is validated; call "
                "load_multiview_attention(checkpoint_dir) first."
            )

    def load_weights(self, weights: dict) -> None:
        self._require_multiview_attention("load weights")
        transformer_weights = weights.get("transformer", weights)
        self.transformer.load_weights(transformer_weights)
        self.transformer.eval()

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
        **kwargs,
    ) -> None:
        self._require_multiview_attention("load its components")
        skip_components = skip_components or []
        self.checkpoint_dir = checkpoint_dir
        self.num_train_timesteps, self.config_flow_shift = _root_inference_schedule(checkpoint_dir)
        self.vlm_use_system_prompt = _root_vlm_use_system_prompt(checkpoint_dir)
        if PipelineComponent.TOKENIZER not in skip_components:
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                checkpoint_dir, subfolder="text_tokenizer"
            )
            self.tokenizer_checkpoint = str(checkpoint_dir)
            self.tokenizer_max_token_bytes = max_token_bytes(self.tokenizer)
        if PipelineComponent.VAE not in skip_components:
            logger.info("Loading VAE...")
            vae_device = (
                torch.device("cpu")
                if PipelineComponent.VAE.value in self.offloader.requested_components()
                else device
            )
            self.vae = load_wan_vae(checkpoint_dir, vae_device, dtype=torch.bfloat16)
            scale_t = getattr(self.vae.config, "scale_factor_temporal", 4)
            scale_s = getattr(self.vae.config, "scale_factor_spatial", 16)
            if (scale_t, scale_s) != (4, 16):
                raise ValueError(
                    "Cosmos3 multiview expects a VAE with 4x temporal and 16x spatial "
                    f"compression, got {scale_t}x and {scale_s}x."
                )
            transformer_t = self.transformer.temporal_compression_factor
            if transformer_t != scale_t:
                raise ValueError(
                    "Cosmos3 multiview needs the transformer's temporal_compression_factor "
                    f"({transformer_t}) to equal the VAE's temporal compression ({scale_t})."
                )
            if getattr(self.transformer, "lidar_proj_in", None) is not None:
                # Loaded with the other components, so a joint request does not load it after
                # the ranks agreed on its inputs. Placed and offloaded with the camera VAE.
                logger.info("Loading LiDAR VAE...")
                self.lidar_vae = Cosmos3LidarVAE.from_pretrained(checkpoint_dir, device=vae_device)
                # Read once here, so a joint request reads no checkpoint file on any rank.
                self._lidar_range_projection = LidarRangeProjection.from_pretrained(checkpoint_dir)
        self.guardrails_disabled = agree_guardrails_disabled(guardrails_disabled())
        if not self.guardrails_disabled:
            # Raises on every rank if cosmos_guardrail is missing; loads on rank 0 only.
            self.safety_checker = load_safety_checker(self.rank, device)

    def offload_pipeline_components(self) -> Dict[str, nn.Module]:
        """The base pipeline's offload components plus the guardrails (rank 0 only).

        A loaded LiDAR VAE joins the ``vae`` component, so a stage naming ``vae`` holds and
        brings onto the GPU the camera and the LiDAR VAE together.
        """
        components = super().offload_pipeline_components()
        components.update(guardrail_offload_components(getattr(self, "safety_checker", None)))
        lidar_vae = getattr(self, "lidar_vae", None)
        vae = components.get(PipelineComponent.VAE.value)
        if lidar_vae is not None and vae is not None:
            components[PipelineComponent.VAE.value] = nn.ModuleList([vae, lidar_vae])
        return components

    def extra_offload_component_names(self) -> Set[str]:
        # Guardrails load on rank 0 only; their names are valid stage entries on every rank.
        return {COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT, COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT}

    # ------------------------------------------------------------------
    # Request surface
    # ------------------------------------------------------------------

    @property
    def default_generation_params(self) -> dict:
        # Sampling values of the reference multiview sample defaults; fps is fixed at 30 for
        # these checkpoints and the resolution is the 480p 16:9 bucket.
        return {
            "height": 480,
            "width": 832,
            "num_frames": 93,
            "num_inference_steps": 35,
            "guidance_scale": 6.0,
            "frame_rate": SUPPORTED_FPS,
        }

    @property
    def extra_param_specs(self) -> Dict[str, ExtraParamSchema]:
        """The multiview request keys; ``lidar`` and ``wsm`` are declared only when the
        transformer has the LiDAR stream (``transformer.lidar_proj_in``), so a checkpoint
        without it rejects them before a request is queued.
        """
        # The validator travels to the coordinator in the READY message, so it is a partial of
        # a module-level function with tuple, str, int and bool arguments (picklable). Before
        # load_standard_components (or with the tokenizer skipped) it counts no caption tokens.
        rig_cameras = tuple(self.transformer.multiview_rig.camera_ids)
        specs = {
            MULTIVIEW_EXTRA_PARAM: ExtraParamSchema(
                # "dict_with_bytes" makes trtllm-serve decode base64 strings under the views'
                # control/vision keys to bytes (``_decode_inline_media``) before the pipeline
                # sees them.
                type="dict_with_bytes",
                default=None,
                description=(
                    "Cameras of the request: model_mode ('image2video' | 'text2video' | "
                    "'video2video'), views "
                    "[{camera_key, caption, control, vision}] (control on every camera or "
                    "none), optional "
                    "per_view_negative_prompt, control_guidance (1.0) and flow_shift "
                    f"(default {DEFAULT_FLOW_SHIFT}). control and vision are encoded MP4/AVI "
                    "video bytes or a uint8 [T, H, W, 3] tensor; over trtllm-serve (JSON) send "
                    "them as plain single-line (unwrapped) base64 strings (no data: URI "
                    "prefix). For video bytes and tensors alike, the size the cover resize to "
                    "the request height x width scales a frame to may be at most "
                    f"{MAX_CAMERA_RESIZE_PIXELS} pixels. An encoded video's coded frame size "
                    f"(width * height) may be at most {MAX_CAMERA_VIDEO_PIXELS} pixels "
                    "(3840x2160); it is decoded "
                    f"{CAMERA_DECODE_BATCH_FRAMES} frames at a time, each batch resized to the "
                    "request size before the next. A caption, and per_view_negative_prompt, "
                    f"may take at most {MAX_CAPTION_TOKENS} tokens in the chat template with "
                    "its system prompt; a longer one is rejected, never truncated."
                ),
                validator=functools.partial(
                    validate_multiview_extra_param,
                    max_views=len(rig_cameras),
                    known_cameras=rig_cameras,
                    tokenizer_checkpoint=getattr(self, "tokenizer_checkpoint", None),
                    max_caption_tokens=MAX_CAPTION_TOKENS,
                    vlm_use_system_prompt=getattr(self, "vlm_use_system_prompt", None),
                ),
            ),
            USE_GUARDRAILS_EXTRA_PARAM: COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM],
        }
        if getattr(self.transformer, "lidar_proj_in", None) is None:
            return specs
        specs[LIDAR_EXTRA_PARAM] = ExtraParamSchema(
            # "bytes" in the type makes trtllm-serve decode base64 strings under the
            # control/condition keys to bytes before the pipeline sees them.
            type="dict_with_bytes",
            default=None,
            description=(
                "Joint camera+LiDAR request (with 'wsm' and 'multiview'): control (bytes of "
                "an HD-map range-map tar archive or a safetensors 'frames' file), optional "
                "condition (bytes of a measured range-map tar archive or a torch.save tensor "
                "clip) and num_conditional_sweeps (default 1). File paths are not accepted; "
                "over trtllm-serve (JSON) send control and condition as plain single-line "
                "(unwrapped) base64 strings (no data: URI prefix). The generated LiDAR range "
                "view is returned in the 'lidar' output field, so the request is served as a "
                "tensor payload."
            ),
            validator=validate_lidar_extra_param,
            requires_tensor_output=True,
        )
        specs[WSM_EXTRA_PARAM] = ExtraParamSchema(
            type="dict",
            default=None,
            description=(
                "WSM control hint of a joint camera+LiDAR request: {} (the camera controls "
                "are the views' controls; weight 1.0 only)."
            ),
            validator=validate_wsm_extra_param,
        )
        return specs

    def classify_request_failure(self, exc: BaseException) -> Optional[str]:
        """Cosmos3 multiview rejects unusable request content with ``ValueError`` and
        reports capacity exhaustion as ``MemoryError``, so those map onto the response
        channel's client / capacity classes."""
        return classify_worker_error(exc)

    def infer(self, req) -> PipelineOutput:
        """Generate a camera-only or a joint camera + LiDAR multiview request.

        A joint request (``extra_params["lidar"]``) returns the camera videos and, in the
        ``lidar`` field, the range view of the generated LiDAR clip.

        Raises:
            ValueError: on an invalid request, including an invalid joint camera + LiDAR
                request, a joint request to a checkpoint without the LiDAR stream, a
                request naming a camera outside the checkpoint rig, or a caption or
                ``per_view_negative_prompt`` over ``MAX_CAPTION_TOKENS`` tokens with the
                system prompt it is tokenized after.
        """
        self._require_multiview_attention("generate")
        extra_params = getattr(req.params, "extra_params", None) or {}
        # A missing key and an explicit None both mean the spec default.
        use_guardrails = extra_params.get(USE_GUARDRAILS_EXTRA_PARAM)
        if use_guardrails is None:
            use_guardrails = COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM].default
        use_guardrails = bool(use_guardrails)
        max_views = len(self.transformer.multiview_rig.camera_ids)
        if extra_params.get(LIDAR_EXTRA_PARAM) is not None:
            joint = resolve_joint_lidar_request(
                req.prompt,
                req.params,
                max_views=max_views,
                lidar_fps=self.transformer.require_lidar_stream().fps,
                known_cameras=self.transformer.multiview_rig.camera_ids,
            )
            # Counted after the joint system prompt the captions are tokenized with
            # (build_joint_lidar_prompts); the spec validator counts them after the multiview
            # transfer prompt.
            try:
                check_caption_tokens(
                    ((view.camera_key, view.caption) for view in joint.camera.views),
                    self.tokenizer,
                    SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
                    MAX_CAPTION_TOKENS,
                    negative_prompt=joint.camera.per_view_negative_prompt,
                    token_bytes=self.tokenizer_max_token_bytes,
                )
            except ValueError as exc:
                raise ValueError(
                    f"Cosmos3 joint camera+LiDAR extra_params['multiview']: {exc}"
                ) from exc
            return self.forward_joint(joint, use_guardrails=use_guardrails).pipeline_output()
        if extra_params.get(WSM_EXTRA_PARAM) is not None:
            raise ValueError(
                "Cosmos3 multiview: extra_params['wsm'] is read only by joint camera+LiDAR "
                "requests (with extra_params['lidar']); a camera-only request takes its WSM "
                "controls from the views."
            )
        request = resolve_multiview_request(
            req.prompt,
            req.params,
            max_views=max_views,
            known_cameras=self.transformer.multiview_rig.camera_ids,
        )
        self._require_vlm_use_system_prompt(request)
        # The spec validator makes the same check on the coordinator when it can load the
        # tokenizer there.
        try:
            check_caption_tokens(
                ((view.camera_key, view.caption) for view in request.views),
                self.tokenizer,
                caption_system_prompt(request.has_control, bool(self.vlm_use_system_prompt)),
                MAX_CAPTION_TOKENS,
                negative_prompt=request.per_view_negative_prompt,
                token_bytes=self.tokenizer_max_token_bytes,
            )
        except ValueError as exc:
            raise ValueError(f"Cosmos3 multiview extra_params['multiview']: {exc}") from exc
        return self.forward(request, use_guardrails=use_guardrails)

    def validate_resolution(self, height: int, width: int, num_frames: int) -> None:
        """The base checks, and ``height`` x ``width`` must be a multiview resolution bucket.

        Raises:
            ValueError: on a non-positive dimension or a size outside the buckets of
                ``multiview_request.MULTIVIEW_VIDEO_SIZES``.
        """
        super().validate_resolution(height, width, num_frames)
        multiview_resolution(height, width)

    def warmup_cache_key(self, height: int, width: int, num_frames: int) -> tuple:
        """``(height, width, num_frames)`` with ``num_frames`` rounded up to ``1 + 4 * k``.

        ``resolve_multiview_request`` applies the same rounding, so a configured warmup frame
        count and a request frame count that run the same shape map to the same key. A missing
        or non-positive frame count is kept as given.
        """
        if num_frames is not None and num_frames >= 1:
            num_frames = round_up_num_frames(num_frames)
        return (height, width, num_frames)

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """One text2video transfer request on every rig camera, in checkpoint order.

        Every camera carries the same synthetic control, a single mid-gray uint8 frame that the
        request path pads to ``num_frames``, so the warmup runs the control item of a transfer
        request. Guardrails are off and the default guidance scale runs both caption branches.
        The request holds no decoded media and no random input, so every rank builds the same
        request.

        The class sets no default warmup shapes: warmup runs only for the shapes given by
        ``compilation.resolutions`` and ``compilation.num_frames``, and ``validate_resolution``
        drops shapes outside the multiview buckets. CUDA graphs are also keyed on the host
        values listed in ``Cosmos3VFMTransformer._register_multiview_cuda_graph_extra_key_fns``,
        so a graph captured here is replayed only by a request that matches all of them: every
        rig camera in checkpoint order, ``text2video``, with a control, and per-camera caption
        lengths equal to those of the warmup captions. The caption text includes the size,
        frame count and fps, and the warmup sets no ``per_view_negative_prompt`` (empty
        unconditional captions), so those must match too for both branches to replay.
        """
        defaults = self.default_generation_params
        cameras = list(self.transformer.multiview_rig.camera_ids)
        control = torch.full((1, height, width, 3), 128, dtype=torch.uint8)
        params = SimpleNamespace(
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=steps,
            guidance_scale=defaults["guidance_scale"],
            frame_rate=defaults["frame_rate"],
            seed=42,
            extra_params={
                MULTIVIEW_EXTRA_PARAM: {
                    "model_mode": "text2video",
                    "views": [
                        {"camera_key": camera, "caption": "warmup", "control": control}
                        for camera in cameras
                    ],
                }
            },
        )
        request = resolve_multiview_request("", params, max_views=len(cameras))
        self.forward(request, use_guardrails=False)

    def _is_text_blocked(self, request: Cosmos3MultiviewRequest) -> bool:
        """Rank 0 checks every camera caption, then the negative prompt; decision broadcast."""
        texts = [view.caption for view in request.views]
        if request.per_view_negative_prompt is not None:
            texts.append(request.per_view_negative_prompt)
        return is_text_blocked(
            texts,
            self.safety_checker if self.rank == 0 else None,
            device=self.device,
            offload_context=lambda: self.offloader.context_if_requested(
                COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT
            ),
        )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        request: Cosmos3MultiviewRequest,
        *,
        use_guardrails: bool = COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM].default,
    ) -> PipelineOutput:
        """Generate ``request``, screened by the guardrails unless disabled.

        With ``use_guardrails`` (and the guardrails not disabled at load), a blocked caption or
        negative prompt returns an empty output, and rank 0 runs the video guardrail on every
        camera's decoded clip and returns no video if any camera is rejected.
        """
        if not isinstance(request, Cosmos3MultiviewRequest):
            raise TypeError("Cosmos3MultiviewPipeline.forward takes a Cosmos3MultiviewRequest.")
        use_guardrails = use_guardrails and not self.guardrails_disabled
        # Every rank takes the same branch: the flag comes from the request and the load-time
        # environment, and the text decision is broadcast from rank 0.
        if use_guardrails and self._is_text_blocked(request):
            return PipelineOutput()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        rig_ids = rig_view_ids(
            request.camera_keys,
            self.transformer.multiview_rig.camera_ids,
            self.transformer.multiview_rig.num_embeddings,
        )
        host_view_ids = tuple(rig_ids.tolist())
        latent_shape = multiview_latent_shape(
            len(request.views), request.num_frames, request.height, request.width
        )
        has_control = request.has_control

        def encode_and_text_inputs(
            control_pixels: Sequence[torch.Tensor], target_pixels: Sequence[torch.Tensor]
        ) -> Tuple[Optional[torch.Tensor], torch.Tensor, List[Tuple[str, MultiviewTextInputs]]]:
            control_latents = self.encode_views(control_pixels) if has_control else None
            target_latents = self.encode_views(target_pixels)
            text_branches = [("cond", self._text_inputs(cond_ids))]
            if request.guidance_scale != 1.0:
                text_branches.append(("uncond", self._text_inputs(uncond_ids)))
            return control_latents, target_latents, text_branches

        def denoise_inputs(
            control_x0: Optional[torch.Tensor], target_x0: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[bool, ...]]:
            num_latent_frames = latent_shape[1]
            target_condition_frames = camera_major_frames(
                list(request.condition_latent_frames), len(request.views), num_latent_frames
            )
            if has_control:
                items_x0 = [control_x0, target_x0]
                items_condition_frames = [None, target_condition_frames]
            else:
                items_x0 = [target_x0]
                items_condition_frames = [target_condition_frames]
            state = self.initial_state(request.seed, items_x0, items_condition_frames)
            sigmas, timesteps = flow_unipc_schedule(
                request.num_inference_steps,
                request.flow_shift,
                num_train_timesteps=self.num_train_timesteps,
                config_shift=self.config_flow_shift,
            )
            timesteps = timesteps.to(self.device)
            noisy_frame_mask = torch.ones(
                1, 1, num_latent_frames, 1, 1, device=self.device, dtype=self.dtype
            )
            noisy_frame_mask[:, :, target_condition_frames] = 0
            host_noisy_frames = tuple(
                frame not in target_condition_frames for frame in range(num_latent_frames)
            )
            return state, sigmas, timesteps, noisy_frame_mask, host_noisy_frames

        # Every rank tokenizes the captions, decodes the camera media, VAE-encodes it (this
        # pipeline has no parallel VAE), builds the caption inputs, the initial state, schedule
        # and noisy-frame mask and copies the rig view ids to the device on its own; all ranks
        # agree on the outcome before the transformer collectives, so a failure on one rank
        # raises on every rank.
        prepare_error = None
        model_inputs = None
        try:
            _, cond_ids, uncond_ids = self.build_prompts(request)
            control_levels, target_levels = self.prepare_view_media(request)
            control_x0, target_x0, branches = encode_and_text_inputs(control_levels, target_levels)
            # Release the per-camera uint8 pixels (host memory) before denoising.
            del control_levels, target_levels
            model_inputs = (
                control_x0,
                target_x0,
                branches,
                *denoise_inputs(control_x0, target_x0),
                rig_ids.to(self.device),
            )
        except Exception as exc:
            prepare_error = exc
        # Dropping the local reference on exit, raised or not, keeps the error's traceback (and
        # the tensors its frames hold) out of a reference cycle with this frame.
        try:
            synchronize_media_prepare_status(prepare_error)
        finally:
            prepare_error = None
        (
            control_x0,
            target_x0,
            branches,
            state,
            sigmas,
            timesteps,
            noisy_frame_mask,
            host_noisy_frames,
            view_ids,
        ) = model_inputs
        del model_inputs

        timer.mark_denoise_start()
        sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
        item_shape = tuple(target_x0.shape)
        try:
            for step_index, timestep in self._profile_denoise_steps(timesteps):
                velocity = self.guided_velocity(
                    state,
                    timestep.reshape(1, 1),
                    branches,
                    guidance=request.guidance_scale,
                    item_shape=item_shape,
                    has_control=has_control,
                    noisy_frame_mask=noisy_frame_mask,
                    view_ids=view_ids,
                    fps=request.fps,
                    step_index=step_index,
                    host_view_ids=host_view_ids,
                    host_noisy_frames=host_noisy_frames,
                )
                state = sampler.step(velocity, state.unsqueeze(0)).squeeze(0)
        finally:
            # Also on failure, so a failed request's caption cache is not kept alive; every
            # transformer instance, including the BF16 one of quant_config.ignore_steps.
            for _, model in self.transformer_quant_models("transformer"):
                model.reset_cache()

        timer.mark_post_start()
        num_control = control_x0.numel() if has_control else 0
        final_target = state[num_control:].view(item_shape)
        num_views = len(request.views)
        # Only rank 0 decodes (this pipeline has no parallel VAE); the others get None.
        video = self.decode_latents(
            final_target, lambda latent: self.decode_views(latent, num_views, request.num_frames)
        )
        if use_guardrails and self.rank == 0 and self.safety_checker is not None:
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                video = check_multiview_video_safety(video, num_views, self.safety_checker)
        timer.mark_end()
        return timer.fill(PipelineOutput(video=video, frame_rate=request.fps))

    @torch.no_grad()
    def forward_joint(
        self,
        joint: Cosmos3JointRequest,
        *,
        use_guardrails: bool = COSMOS3_EXTRA_SPECS[USE_GUARDRAILS_EXTRA_PARAM].default,
    ) -> Cosmos3JointOutput:
        """Generate the camera videos and the LiDAR clip of a joint camera + LiDAR request.

        The guardrails screen the request as in :meth:`forward`; a blocked caption returns an
        empty output and a rejected camera video no video. Either way no LiDAR clip is
        returned.
        """
        if not isinstance(joint, Cosmos3JointRequest):
            raise TypeError("Cosmos3MultiviewPipeline.forward_joint takes a Cosmos3JointRequest.")
        request, lidar_request = joint.camera, joint.lidar
        require_joint_control_frame_ids(lidar_request.control)
        require_joint_camera_request(request)
        lidar_fps = self.transformer.require_lidar_stream().fps
        if lidar_request.lidar_fps != lidar_fps:
            # infer resolves the request at the checkpoint's rate: a mismatch is internal.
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
        rig_ids = rig_view_ids(
            request.camera_keys,
            self.transformer.multiview_rig.camera_ids,
            self.transformer.multiview_rig.num_embeddings,
        )
        host_view_ids = tuple(rig_ids.tolist())
        latent_shape = multiview_latent_shape(
            len(request.views), request.num_frames, request.height, request.width
        )

        def encode_and_text_inputs(control_levels, target_levels, lidar_inputs):
            control_x0 = self.encode_views(control_levels)
            target_x0 = self.encode_views(target_levels)
            if lidar_inputs.frame_ids is None:
                raise RuntimeError(
                    "Cosmos3 joint camera+LiDAR control yielded no source frame IDs."
                )
            lidar_x0 = self.encode_lidar_items(lidar_inputs)
            num_sweeps = lidar_x0[-1].shape[2]
            if num_sweeps != lidar_request.num_lidar_sweeps:
                raise RuntimeError(
                    f"Cosmos3 LiDAR VAE encoded {num_sweeps} latent sweeps, expected "
                    f"{lidar_request.num_lidar_sweeps}."
                )
            branches = [("cond", self._text_inputs(cond_ids))]
            if request.guidance_scale != 1.0:
                branches.append(("uncond", self._text_inputs(uncond_ids)))
            return control_x0, target_x0, lidar_x0, branches

        def denoise_inputs(control_x0, target_x0, lidar_x0, num_condition_sweeps):
            num_sweeps = lidar_x0[-1].shape[2]
            num_latent_frames = latent_shape[1]
            target_condition_frames = camera_major_frames(
                list(request.condition_latent_frames), len(request.views), num_latent_frames
            )
            state = self.initial_joint_state(
                request.seed,
                [control_x0, target_x0],
                [None, target_condition_frames],
                lidar_x0,
                num_condition_sweeps,
            )
            sigmas, timesteps = flow_unipc_schedule(
                request.num_inference_steps,
                request.flow_shift,
                num_train_timesteps=self.num_train_timesteps,
                config_shift=self.config_flow_shift,
            )
            timesteps = timesteps.to(self.device)
            noisy_frame_mask = torch.ones(
                1, 1, num_latent_frames, 1, 1, device=self.device, dtype=self.dtype
            )
            noisy_frame_mask[:, :, target_condition_frames] = 0
            host_noisy_frames = tuple(
                frame not in target_condition_frames for frame in range(num_latent_frames)
            )
            target_mask = lidar_condition_mask(num_sweeps, num_condition_sweeps, is_control=False)
            lidar = Cosmos3LidarDenoiseLayout(
                item_shape=tuple(lidar_x0[-1].shape),
                num_items=len(lidar_x0),
                num_condition_sweeps=num_condition_sweeps,
                noisy_sweeps=(1.0 - target_mask)
                .view(1, 1, num_sweeps, 1, 1)
                .to(device=self.device, dtype=self.dtype),
            )
            return state, sigmas, timesteps, noisy_frame_mask, host_noisy_frames, lidar

        # Every rank tokenizes the captions, reads the camera media and the LiDAR control,
        # VAE-encodes both (this pipeline has no parallel VAE), builds the caption inputs, the
        # initial joint state, schedule, masks and LiDAR layout and copies the rig view ids to
        # the device on its own; all ranks agree on the outcome before the transformer
        # collectives, so a failure on one rank raises on every rank.
        prepare_error = None
        model_inputs = None
        try:
            _, cond_ids, uncond_ids = self.build_joint_prompts(request)
            control_levels, target_levels = self.prepare_view_media(request)
            lidar_inputs = self.load_lidar_inputs(lidar_request)
            view_ids = rig_ids.to(self.device)
            control_x0, target_x0, lidar_x0, branches = encode_and_text_inputs(
                control_levels, target_levels, lidar_inputs
            )
            # Release the per-camera uint8 pixels and the LiDAR range clips (host memory)
            # before denoising; only the source frame IDs are returned with the sample.
            del control_levels, target_levels
            lidar_frame_ids = lidar_inputs.frame_ids
            num_condition_sweeps = Cosmos3LidarVAE.get_latent_num_frames(
                lidar_inputs.num_condition_sweeps
            )
            del lidar_inputs
            model_inputs = (
                control_x0,
                target_x0,
                branches,
                *denoise_inputs(control_x0, target_x0, lidar_x0, num_condition_sweeps),
                view_ids,
                lidar_frame_ids,
            )
            # The joint state holds the LiDAR latents' values and the layout their shape.
            del lidar_x0
        except Exception as exc:
            prepare_error = exc
        # Dropping the local reference on exit, raised or not, keeps the error's traceback (and
        # the tensors its frames hold) out of a reference cycle with this frame.
        try:
            synchronize_media_prepare_status(prepare_error)
        finally:
            prepare_error = None
        (
            control_x0,
            target_x0,
            branches,
            state,
            sigmas,
            timesteps,
            noisy_frame_mask,
            host_noisy_frames,
            lidar,
            view_ids,
            lidar_frame_ids,
        ) = model_inputs
        del model_inputs

        timer.mark_denoise_start()
        sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
        item_shape = tuple(target_x0.shape)
        try:
            for step_index, timestep in self._profile_denoise_steps(timesteps):
                velocity = self.guided_velocity(
                    state,
                    timestep.reshape(1, 1),
                    branches,
                    guidance=request.guidance_scale,
                    item_shape=item_shape,
                    has_control=True,
                    noisy_frame_mask=noisy_frame_mask,
                    view_ids=view_ids,
                    fps=request.fps,
                    step_index=step_index,
                    host_view_ids=host_view_ids,
                    host_noisy_frames=host_noisy_frames,
                    lidar=lidar,
                )
                state = sampler.step(velocity, state.unsqueeze(0)).squeeze(0)
        finally:
            # Also on failure, so a failed request's caption cache is not kept alive; every
            # transformer instance, including the BF16 one of quant_config.ignore_steps.
            for _, model in self.transformer_quant_models("transformer"):
                model.reset_cache()

        timer.mark_post_start()
        num_camera_item = control_x0.numel()
        final_target = state[num_camera_item : 2 * num_camera_item].view(item_shape)
        lidar_start = 2 * num_camera_item + (lidar.num_items - 1) * lidar.item_numel
        final_lidar = state[lidar_start:].view(lidar.item_shape)
        num_views = len(request.views)
        # Only rank 0 decodes (this pipeline has no parallel VAE); the others get None.
        video, lidar_metric = self.decode_latents(
            final_target,
            lambda latent: self.decode_views(latent, num_views, request.num_frames),
            extra_latents={"lidar": (final_lidar, self.decode_lidar)},
        )
        if use_guardrails and self.rank == 0 and self.safety_checker is not None:
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                video = check_multiview_video_safety(video, num_views, self.safety_checker)
        timer.mark_end()
        output = timer.fill(PipelineOutput(video=video, frame_rate=request.fps))
        if video is None:
            # A rank that does not decode returns no sample; a rejected camera video withholds
            # the whole sample.
            lidar_metric = None
        return Cosmos3JointOutput(
            output=output,
            lidar=lidar_metric,
            lidar_frame_ids=None if video is None else lidar_frame_ids,
            lidar_range_projection=projection,
        )

    def build_joint_prompts(
        self, request: Cosmos3MultiviewRequest
    ) -> Tuple[Cosmos3MultiviewPrompts, List[List[int]], List[List[int]]]:
        """Joint camera + LiDAR per-camera captions and their chat-template ids."""
        prompts = build_joint_lidar_prompts(
            [view.caption.strip() for view in request.views],
            request.camera_keys,
            negative_prompt=request.per_view_negative_prompt,
            fps=int(request.fps),
            num_frames=request.num_frames,
            height=request.height,
            width=request.width,
            aspect_ratio=request.aspect_ratio,
        )
        cond_ids, uncond_ids = tokenize_per_view_prompts(prompts, self.tokenizer)
        return prompts, cond_ids, uncond_ids

    def _require_lidar_vae(self) -> Cosmos3LidarVAE:
        if self.lidar_vae is None:
            raise RuntimeError(
                "Cosmos3 joint camera+LiDAR needs the LiDAR VAE, which load_standard_components "
                "loads with the VAE for a checkpoint whose transformer declares the LiDAR stream."
            )
        return self.lidar_vae

    def lidar_range_projection(self) -> LidarRangeProjection:
        """The checkpoint's ``lidar_vae/config.json`` ``range_projection``.

        The one load_standard_components read with the LiDAR VAE; never read during a request.

        Raises:
            RuntimeError: if no range projection was cached at load, as for a LiDAR
                checkpoint loaded with the VAE skipped.
        """
        projection = getattr(self, "_lidar_range_projection", None)
        if projection is None:
            raise RuntimeError(
                "Cosmos3 joint camera+LiDAR needs the LiDAR range projection, which "
                "load_standard_components reads with the LiDAR VAE for a checkpoint whose "
                "transformer declares the LiDAR stream."
            )
        return projection

    def load_lidar_inputs(self, request: Cosmos3LidarRequest) -> Cosmos3LidarInputs:
        """The LiDAR control (and measured prefix) of a joint request, on the CPU.

        Raises:
            ValueError: on unusable LiDAR inputs, including bytes that are not a valid
                archive (see :func:`lidar_inputs.load_joint_lidar_inputs`).
            RuntimeError: from :meth:`lidar_range_projection` if no range projection was
                cached at load, as for a LiDAR checkpoint loaded with the VAE skipped.
        """
        return load_joint_lidar_inputs(request, self.lidar_range_projection())

    def encode_lidar_items(self, lidar_inputs: Cosmos3LidarInputs) -> List[torch.Tensor]:
        """float32 ``[1, C, S, h, w]`` LiDAR VAE latents of the control, then the target.

        The target is a zero range clip carrying the measured prefix, if any, in its first
        sweeps. Each item is encoded on its own.
        """
        vae = self._require_lidar_vae()
        control = lidar_inputs.control
        target = torch.zeros_like(control)
        if lidar_inputs.condition is not None:
            target[:, : lidar_inputs.condition.shape[1]] = lidar_inputs.condition.to(target)
        # The LiDAR VAE is part of the ``vae`` offload component.
        with self.offloader.context_if_requested(PipelineComponent.VAE.value):
            return [
                vae.encode(item.unsqueeze(0).to(self.device)).float() for item in (control, target)
            ]

    def initial_joint_state(
        self,
        seed: int,
        camera_items_x0: Sequence[torch.Tensor],
        camera_condition_frames: Sequence[Optional[Sequence[int]]],
        lidar_items_x0: Sequence[torch.Tensor],
        num_condition_sweeps: int,
    ) -> torch.Tensor:
        """Flat float32 joint state ``[camera items | LiDAR items]``: the camera state of
        :meth:`initial_state`, then :func:`lidar_joint.lidar_initial_state`."""
        camera_state = self.initial_state(seed, camera_items_x0, camera_condition_frames)
        lidar_state = lidar_initial_state(seed, lidar_items_x0, num_condition_sweeps)
        return torch.cat([camera_state, lidar_state])

    def decode_lidar(self, latent: torch.Tensor) -> torch.Tensor:
        """LiDAR VAE decode of the target latent: float32 metric ``[1, 3, S, H, W]``."""
        vae = self._require_lidar_vae()
        # The LiDAR VAE is part of the ``vae`` offload component.
        with self.offloader.context_if_requested(PipelineComponent.VAE.value):
            return vae.decode(latent)

    def build_prompts(
        self, request: Cosmos3MultiviewRequest
    ) -> Tuple[Cosmos3MultiviewPrompts, List[List[int]], List[List[int]]]:
        """Per-camera conditional and unconditional captions and their chat-template ids.

        With controls the captions end with the control sentence and are tokenized after the
        multiview system prompt. Without controls, as the reference builds a multiview sample
        without a transfer hint, they carry no control sentence and are tokenized after the
        default image system prompt when the checkpoint's ``vlm_config.use_system_prompt`` is
        true, else without a system turn.

        Raises:
            RuntimeError: for a request without controls before ``load_standard_components``
                has read ``vlm_config.use_system_prompt``.
        """
        prompts = build_per_view_prompts(
            [view.caption.strip() for view in request.views],
            request.camera_keys,
            # The reference RGB route reads the caption task from the model config, which never
            # carries it, so it always uses the AV multiview system prompt.
            caption_task=None,
            negative_prompt=request.per_view_negative_prompt,
            fps=int(request.fps),
            num_frames=request.num_frames,
            height=request.height,
            width=request.width,
            aspect_ratio=request.aspect_ratio,
            control_hint_names=CONTROL_HINT_NAMES,
            emphasize_control=request.has_control,
            use_system_prompt=request.has_control,
        )
        self._require_vlm_use_system_prompt(request)
        if not request.has_control and self.vlm_use_system_prompt:
            # The reference tokenizes these captions with the chat template's default image
            # system prompt.
            prompts = dataclasses.replace(prompts, system_prompt=COSMOS3_T2I_SYSTEM_PROMPT)
        cond_ids, uncond_ids = tokenize_per_view_prompts(prompts, self.tokenizer)
        return prompts, cond_ids, uncond_ids

    def _require_vlm_use_system_prompt(self, request: Cosmos3MultiviewRequest) -> None:
        """Raise ``RuntimeError`` for a request without controls before
        ``load_standard_components`` has read ``vlm_config.use_system_prompt``."""
        if not request.has_control and self.vlm_use_system_prompt is None:
            raise RuntimeError(
                "Cosmos3MultiviewPipeline cannot build captions without controls before "
                "load_standard_components reads the root config.json "
                "vlm_config.use_system_prompt."
            )

    def _text_inputs(self, per_view_chat_ids: Sequence[Sequence[int]]) -> MultiviewTextInputs:
        """Model text input, one row per camera caption: ``[V, S]`` ids, 0/1 mask, row lengths.

        A row is the caption's chat-template ids, end of text and start of generation; shorter
        rows are right-padded (mask 0).
        """
        suffix = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        ]
        rows = [list(chat_ids) + suffix for chat_ids in per_view_chat_ids]
        if not rows:
            raise ValueError("Cosmos3 multiview needs at least one caption.")
        length = max(len(row) for row in rows)
        text_ids = torch.zeros(len(rows), length, dtype=torch.long)
        text_mask = torch.zeros(len(rows), length, dtype=torch.long)
        for index, row in enumerate(rows):
            text_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
            text_mask[index, : len(row)] = 1
        return MultiviewTextInputs(
            text_ids.to(self.device),
            text_mask.to(self.device),
            tuple(len(row) for row in rows),
        )

    def _decode_media(self, data: bytes, max_frames: int, height: int, width: int) -> torch.Tensor:
        """Encoded video -> uint8 ``[3, T, height, width]`` CPU model levels of its first frames.

        ``T`` is ``max_frames``, or the container's frame count when that is smaller. ``data``
        is passed as bytes to ``nvc.SimpleDecoder``, which decodes the frames on NVDEC at the
        source resolution. Before any frame is decoded, the stream's coded width and height are
        read from its metadata: their product may not exceed ``MAX_CAMERA_VIDEO_PIXELS``
        (3840 x 2160), and the size the cover resize to ``height`` x ``width`` scales them to
        (:func:`cover_resize_size`) may not exceed ``MAX_CAMERA_RESIZE_PIXELS``. The frames are
        then decoded in order, ``CAMERA_DECODE_BATCH_FRAMES`` at a time; each batch is copied
        to the host and converted by :func:`prepare_view_pixels` into the preallocated output
        before the next batch is decoded, so at most one batch is held at the source resolution.

        The container is first demuxed on the CPU (:func:`video_stream_info`, FFmpeg, no NVDEC
        session): bytes it cannot parse raise ``ValueError``, and the coded size it reports is
        checked against both budgets before the decoder is created. A demuxable stream for which
        ``nvc.SimpleDecoder`` cannot be created raises ``RuntimeError``: an unsupported codec or
        profile and a driver or decoder-session failure raise the same
        ``nvc.PyNvVCException``, so neither is reported as the client's media. Every check
        made once the decoder is open raises ``ValueError``. Exceptions not listed below
        propagate unchanged.

        Raises:
            ImportError: if PyNvVideoCodec is not installed.
            RuntimeError: if ``nvc.SimpleDecoder`` cannot be created for a stream the CPU
                demuxer reads and whose demuxed coded size is within both budgets.
            ValueError: if the CPU demuxer cannot read the container or a usable frame size
                from it (a corrupt, truncated or unsupported container); if
                the coded frame size cannot be read, is not positive or exceeds
                ``MAX_CAMERA_VIDEO_PIXELS``; if its cover-resize size exceeds
                ``MAX_CAMERA_RESIZE_PIXELS``; if the frame count cannot be read, a frame fails
                to decode, the video has no frames, or fewer than ``T`` frames decode (a
                truncated stream); if a decoded frame's size differs from the coded size the
                stream declares.
        """
        try:
            import PyNvVideoCodec as nvc
        except ImportError as exc:
            raise ImportError(
                "PyNvVideoCodec is required to decode Cosmos3 multiview camera videos; "
                "install the declared dependency (pip install PyNvVideoCodec)."
            ) from exc

        info = video_stream_info(data)
        if info is None:
            raise ValueError(
                "Cosmos3 multiview could not demux a camera video: it is corrupt, truncated or "
                "not a supported video container, or reports no usable frame size."
            )
        # The demuxed coded size is budgeted before an NVDEC session is opened; the decoder's
        # own header is budgeted again below.
        _check_camera_frame_budget(info.width, info.height, height, width)
        # A bare "cuda" device has no index; each rank selects its GPU with set_device.
        gpu_id = self.device.index
        if gpu_id is None:
            gpu_id = torch.cuda.current_device()
        try:
            decoder = nvc.SimpleDecoder(
                data,
                gpu_id=gpu_id,
                use_device_memory=True,
                output_color_type=nvc.OutputColorType.RGB,
            )
        except nvc.PyNvVCException as exc:
            raise RuntimeError(
                "Cosmos3 multiview could not open the NVDEC decoder for a camera video: the "
                "codec or profile may be unsupported on this GPU, or the decoder session could "
                f"not be created: {exc}"
            ) from exc
        try:
            metadata = decoder.get_stream_metadata()
            coded_width, coded_height = int(metadata.width), int(metadata.height)
        except (nvc.PyNvVCException, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Cosmos3 multiview could not read the frame size of a camera video (corrupt or "
                f"unsupported stream for this deployment's decoder): {exc}"
            ) from exc
        if coded_width <= 0 or coded_height <= 0:
            raise ValueError(
                "Cosmos3 multiview camera video reports an unusable frame size "
                f"{coded_width}x{coded_height}."
            )
        _check_camera_frame_budget(coded_width, coded_height, height, width)
        try:
            count = min(len(decoder), max_frames)
        except nvc.PyNvVCException as exc:
            raise ValueError(
                "Cosmos3 multiview could not read the frame count of a camera video (corrupt or "
                f"unsupported stream for this deployment's decoder): {exc}"
            ) from exc
        if count <= 0:
            raise ValueError("Cosmos3 multiview camera video contains no frames.")
        levels = torch.empty((3, count, height, width), dtype=torch.uint8, device="cpu")
        read = 0
        while read < count:
            try:
                batch = decoder.get_batch_frames(min(CAMERA_DECODE_BATCH_FRAMES, count - read))
            except nvc.PyNvVCException as exc:
                raise ValueError(
                    "Cosmos3 multiview could not decode a camera video (corrupt or unsupported "
                    f"stream for this deployment's decoder): {exc}"
                ) from exc
            if not batch:
                # The stream ended before the frame count its container declares.
                break
            frames = [torch.from_dlpack(frame) for frame in batch[: count - read]]
            for index, frame in enumerate(frames, start=read):
                if tuple(frame.shape[:2]) != (coded_height, coded_width):
                    raise ValueError(
                        f"Cosmos3 multiview camera video frame {index} is {frame.shape[1]}x"
                        f"{frame.shape[0]}; the stream declares {coded_width}x{coded_height}."
                    )
            # The frames are views of the decoder's surfaces: copy them to the host before
            # the next batch is decoded.
            host_frames = torch.stack(frames).cpu()
            del frame, frames, batch
            stop = read + host_frames.shape[0]
            levels[:, read:stop] = prepare_view_pixels(host_frames, height, width)
            del host_frames
            read = stop
        del decoder
        if read < count:
            raise ValueError(
                f"Cosmos3 multiview decoded {read} of the first {count} camera frames."
            )
        return levels

    def prepare_view_media(
        self, request: Cosmos3MultiviewRequest
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """uint8 ``[3, F, H, W]`` control and target pixels of every camera, in request order.

        The target is the camera's first ``request.num_vision_frames`` vision frames with the
        last one repeated (image2video: the first frame; video2video: the first five); the
        text2video target is a mid-gray canvas. The control list is empty without controls.

        Raises:
            ValueError: if a camera's media cannot be loaded; the message is prefixed with the
                camera key and the media field (``control`` or ``vision``).
            RuntimeError: on any plain ``RuntimeError`` while loading a camera's media (e.g. its
                video decoder cannot be opened); the message carries the same prefix.
                Subclasses of ``RuntimeError`` (e.g. ``torch.cuda.OutOfMemoryError``) propagate
                unchanged.
        """
        size = dict(height=request.height, width=request.width, decode=self._decode_media)
        num_frames = request.num_frames

        def load(view, field, max_frames):
            try:
                return load_view_media(getattr(view, field), max_frames=max_frames, **size)
            except ValueError as exc:
                raise ValueError(f"camera {view.camera_key!r} {field}: {exc}") from exc
            except RuntimeError as exc:
                if type(exc) is not RuntimeError:
                    raise
                raise RuntimeError(f"camera {view.camera_key!r} {field}: {exc}") from exc

        controls, targets = [], []
        for view in request.views:
            if view.control is not None:
                control = load(view, "control", num_frames)
                controls.append(pad_view_frames(control, num_frames))
            if view.vision is not None:
                condition = load(view, "vision", request.num_vision_frames)
                targets.append(pad_view_frames(condition, num_frames))
            else:
                gray = (3, num_frames, request.height, request.width)
                targets.append(torch.full(gray, 128, dtype=torch.uint8))
        return controls, targets

    def _latent_scale(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-channel ``(mean, 1 / std)`` of the latent normalization, ``[1, C, 1, 1, 1]``.

        Both are built in the VAE dtype and the reciprocal is taken in that dtype, so
        ``1 / std`` is the reciprocal of the rounded std, rounded again.
        """
        dtype = self.vae.dtype
        mean = torch.tensor(self.vae.config.latents_mean, dtype=dtype, device=self.device)
        std = torch.tensor(self.vae.config.latents_std, dtype=dtype, device=self.device)
        shape = (1, -1, 1, 1, 1)
        return mean.view(shape), (1.0 / std).view(shape)

    def encode_views(self, view_levels: Sequence[torch.Tensor]) -> torch.Tensor:
        """VAE-encode every camera separately: float32 ``[1, C, V*T, h, w]``, camera-major."""
        mean, inv_std = self._latent_scale()
        latents = []
        for levels in view_levels:
            video = normalize_levels(levels, self.device).to(self.vae.dtype)
            with self.offloader.context_if_requested(PipelineComponent.VAE.value):
                mu = self.vae.encode(video).latent_dist.mode()
            latents.append(((mu - mean) * inv_std).contiguous().float())
            del video
        return torch.cat(latents, dim=2)

    def initial_state(
        self,
        seed: int,
        items_x0: Sequence[torch.Tensor],
        condition_frames: Sequence[Optional[Sequence[int]]],
    ) -> torch.Tensor:
        """Flat float32 sampler state ``[item0 | item1 | ...]``.

        ``condition_frames[i]`` lists the latent frames of item ``i`` that start clean; ``None``
        conditions every frame (controls), so that item's state is its ``x0`` and it draws no
        noise. Every other item draws its own noise with ``seed``.
        """
        parts = []
        for x0, frames in zip(items_x0, condition_frames, strict=True):
            if frames is None:
                parts.append(x0.float().reshape(-1))
                continue
            noise = self.initial_noise(seed, tuple(x0.shape)).to(x0.device)
            mask = torch.zeros(1, 1, x0.shape[2], 1, 1, dtype=torch.float32, device=x0.device)
            mask[:, :, list(frames)] = 1.0
            blended = mask * x0 + (1.0 - mask) * noise
            parts.append(blended.reshape(-1))
        return torch.cat(parts)

    def initial_noise(self, seed: int, shape: Tuple[int, ...]) -> torch.Tensor:
        return multiview_initial_noise(seed, shape)

    def branch_velocity(
        self,
        state: torch.Tensor,
        timestep: torch.Tensor,
        text: MultiviewTextInputs,
        *,
        item_shape: Tuple[int, ...],
        has_control: bool,
        noisy_frame_mask: torch.Tensor,
        view_ids: torch.Tensor,
        fps: float,
        branch: str,
        step_index: int,
        host_view_ids: Tuple[int, ...],
        host_noisy_frames: Tuple[bool, ...],
        lidar: Optional[Cosmos3LidarDenoiseLayout] = None,
    ) -> torch.Tensor:
        """Masked network velocity of one caption branch, flat ``[control | target]``, or flat
        ``[target]`` without ``has_control``.

        ``host_view_ids`` and ``host_noisy_frames`` are the values of ``view_ids`` and of
        ``noisy_frame_mask`` on the host.

        With ``lidar`` the state continues with the LiDAR items, which one transformer call
        predicts together with the cameras: flat ``[control | target | LiDAR items]``. LiDAR
        controls get zero velocity, the LiDAR target its prediction on the noisy sweeps only.
        """
        del branch, step_index  # Identify the call for callers that wrap this method.
        num_control = int(torch.Size(item_shape).numel()) if has_control else 0
        num_target = int(torch.Size(item_shape).numel())
        if lidar is None and state.numel() != num_control + num_target:
            raise RuntimeError(
                f"Cosmos3 multiview state holds {state.numel()} values, expected "
                f"{num_control + num_target} ({'control and ' if has_control else ''}target "
                f"items of {list(item_shape)})."
            )
        control = state[:num_control].view(item_shape).to(self.dtype) if has_control else None
        target = state[num_control : num_control + num_target].view(item_shape).to(self.dtype)
        lidar_kwargs = {}
        if lidar is not None:
            lidar_state = state[num_control + num_target :]
            if lidar_state.numel() != lidar.num_items * lidar.item_numel:
                raise RuntimeError(
                    f"Cosmos3 joint state holds {lidar_state.numel()} LiDAR values, expected "
                    f"{lidar.num_items} items of {list(lidar.item_shape)}."
                )
            lidar_kwargs = dict(
                lidar_latents=lidar_state.view(lidar.num_items, *lidar.item_shape).to(self.dtype),
                lidar_num_condition_sweeps=lidar.num_condition_sweeps,
            )
        text_ids, text_mask, caption_lens = text
        raw_timestep = timestep.reshape(-1)
        # The text tower runs again for every call: each branch reads its own caption.
        self.transformer.reset_cache()
        result = self.transformer(
            hidden_states=target,
            timestep=raw_timestep / self.num_train_timesteps,
            raw_timestep=raw_timestep,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=tuple(item_shape[2:]),
            fps=fps,
            noisy_frame_mask=noisy_frame_mask,
            offload_context=self.offloader.context_if_requested,
            # A tensor, not a list: the CUDA-graph runner refreshes tensor arguments only.
            control_latents=control,
            view_ids=view_ids,
            multiview_host_inputs=MultiviewHostInputs(
                view_ids=host_view_ids,
                caption_lens=caption_lens,
                noisy_frames=host_noisy_frames,
            ),
            **lidar_kwargs,
        )
        target_velocity = result.video * noisy_frame_mask.to(result.video.dtype)
        if not has_control and lidar is None:
            return target_velocity.reshape(-1)
        # Controls are clean context: zero velocity.
        parts = [target_velocity.reshape(-1)]
        if has_control:
            parts.insert(0, torch.zeros_like(target_velocity).reshape(-1))
        if lidar is not None:
            lidar_velocity = result.lidar * lidar.noisy_sweeps.to(result.lidar.dtype)
            parts += [torch.zeros_like(lidar_velocity).reshape(-1)] * (lidar.num_items - 1)
            parts.append(lidar_velocity.reshape(-1))
        return torch.cat(parts)

    def guided_velocity(
        self,
        state: torch.Tensor,
        timestep: torch.Tensor,
        branches: Sequence[Tuple[str, MultiviewTextInputs]],
        *,
        guidance: float,
        step_index: int,
        **kwargs,
    ) -> torch.Tensor:
        """``u + g * (c - u)`` over the conditional and unconditional branch velocities.

        With CFG parallelism (``cfg_size == 2``) and both branches, each CFG rank runs only its
        own branch and the velocities are all-gathered over the CFG group before the combine.
        """
        vgm = self.pipeline_config.visual_gen_mapping
        if vgm is not None and vgm.cfg_size == 2 and len(branches) == 2:
            name = "cond" if vgm.is_cfg_conditional else "uncond"

            def forward_fn(
                local_state: torch.Tensor,
                _extra_latents: dict,
                index: int,
                t: torch.Tensor,
                text: MultiviewTextInputs,
                _extras: dict,
            ) -> torch.Tensor:
                return self.branch_velocity(
                    local_state, t, text, branch=name, step_index=index, **kwargs
                )

            velocity, _, _, _ = self._denoise_step_cfg_parallel(
                latents=state,
                extra_stream_latents={},
                step_index=step_index,
                timestep=timestep,
                local_embeds=dict(branches)[name],
                forward_fn=forward_fn,
                guidance_scale=guidance,
                guidance_rescale=0.0,
                seq_parallel_size=vgm.seq_size,
                local_extras={},
            )
            return velocity
        velocities = {
            name: self.branch_velocity(
                state, timestep, text, branch=name, step_index=step_index, **kwargs
            )
            for name, text in branches
        }
        if "uncond" not in velocities:
            return velocities["cond"]
        cond, uncond = velocities["cond"], velocities["uncond"]
        return uncond + guidance * (cond - uncond)

    def decode_views(self, latent: torch.Tensor, num_views: int, num_frames: int) -> torch.Tensor:
        """Decode every camera separately: uint8 ``[1, V*F, H, W, 3]``, camera-major."""
        mean, inv_std = self._latent_scale()
        frames = []
        for view_latent in latent.chunk(num_views, dim=2):
            z = view_latent.to(self.vae.dtype) / inv_std + mean
            with self.offloader.context_if_requested(PipelineComponent.VAE.value):
                decoded = self.vae.decode(z, return_dict=False)[0].float()
            if decoded.shape[2] != num_frames:
                raise RuntimeError(
                    f"Cosmos3 multiview VAE decoded {decoded.shape[2]} frames, expected "
                    f"{num_frames}."
                )
            frames.append(frames_to_uint8(((1.0 + decoded) / 2).clamp(0, 1)[0]))
        return torch.cat(frames, dim=0).unsqueeze(0)


def _check_camera_frame_budget(
    coded_width: int, coded_height: int, height: int, width: int
) -> None:
    """Budget a camera video's coded frame size for a ``height`` x ``width`` request.

    Raises:
        ValueError: if ``coded_width * coded_height`` exceeds ``MAX_CAMERA_VIDEO_PIXELS``, or
            the cover resize to ``height`` x ``width`` exceeds ``MAX_CAMERA_RESIZE_PIXELS``.
    """
    if coded_width * coded_height > MAX_CAMERA_VIDEO_PIXELS:
        raise ValueError(
            f"Cosmos3 multiview camera video is {coded_width}x{coded_height} "
            f"({coded_width * coded_height} pixels per frame); at most "
            f"{MAX_CAMERA_VIDEO_PIXELS} (3840x2160) are supported."
        )
    check_cover_resize_budget(coded_height, coded_width, height, width)


def _root_inference_schedule(checkpoint_dir: str) -> Tuple[int, float]:
    """``(num_train_timesteps, shift)`` of the root config's flow inference schedule.

    Raises:
        ValueError: on dynamic shifting, a scheduler other than UniPC, a
            ``num_train_timesteps`` that is not an integer of at least 2, or a ``shift`` that
            is not a finite positive number.
    """
    path = Path(checkpoint_dir) / "config.json"
    with open(path) as f:
        root = json.load(f)
    model_config = (root.get("model") or {}).get("config") or {}
    schedule = model_config.get("rectified_flow_inference_config") or {}
    num_train_timesteps = schedule.get("num_train_timesteps", 1000)
    shift = schedule.get("shift", 1.0)
    if schedule.get("use_dynamic_shifting", False):
        raise ValueError(f"{path}: dynamic flow shifting is not supported for multiview sampling.")
    scheduler_type = schedule.get("scheduler_type", "unipc")
    if scheduler_type != "unipc":
        raise ValueError(f"{path}: unsupported multiview scheduler_type {scheduler_type!r}.")
    if (
        isinstance(num_train_timesteps, bool)
        or not isinstance(num_train_timesteps, int)
        or num_train_timesteps < 2
    ):
        raise ValueError(
            f"{path}: rectified_flow_inference_config.num_train_timesteps must be an integer "
            f">= 2, got {num_train_timesteps!r}."
        )
    if (
        isinstance(shift, bool)
        or not isinstance(shift, (int, float))
        or not math.isfinite(shift)
        or shift <= 0
    ):
        raise ValueError(
            f"{path}: rectified_flow_inference_config.shift must be a finite positive number, "
            f"got {shift!r}."
        )
    return num_train_timesteps, float(shift)


def _root_vlm_use_system_prompt(checkpoint_dir: str) -> bool:
    """The root config's ``model.config.vlm_config.use_system_prompt``; ``False`` when absent.

    Raises:
        ValueError: if the value is present but not a boolean.
    """
    path = Path(checkpoint_dir) / "config.json"
    with open(path) as f:
        root = json.load(f)
    model_config = (root.get("model") or {}).get("config") or {}
    value = (model_config.get("vlm_config") or {}).get("use_system_prompt", False)
    if not isinstance(value, bool):
        raise ValueError(
            f"{path}: model.config.vlm_config.use_system_prompt must be a boolean, got {value!r}."
        )
    return value
