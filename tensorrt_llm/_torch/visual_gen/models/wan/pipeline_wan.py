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

import os
import time
from io import BytesIO
from typing import List, Optional, Union

import diffusers
import PIL.Image
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from transformers import AutoTokenizer, UMT5EncoderModel

from tensorrt_llm._torch.visual_gen.attention.backends.sparse.vsa import (
    VSAMetadataBuilder,
    set_vsa_forward_context,
)
from tensorrt_llm._torch.visual_gen.cache.teacache import (
    ExtractorConfig,
    register_extractor_from_config,
)
from tensorrt_llm._torch.visual_gen.models.wan.defaults import (
    get_wan_default_params,
    get_wan_extra_param_specs,
)
from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan_utils import retrieve_latents
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.utils import make_noise_generator, postprocess_video_tensor
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.logger import logger

from .transformer_wan import WanTransformer3DModel
from .vae_loader import load_wan_vae
from .wan_vae import enable_fused_norm_silu

# Supported Wan models:
# - Wan2.1-T2V-14B: Single-stage text-to-video (14B parameters)
# - Wan2.1-T2V-1.3B: Single-stage text-to-video (1.3B parameters)
# - Wan2.2-T2V-A14B: Two-stage text-to-video (14B, boundary_ratio for high/low-noise stages; supports 480P & 720P)
# - Wan2.2-TI2V-5B: Single-stage, text-to-video and image-to-video (5B; supports 720P)

WAN_TEACACHE_COEFFICIENTS = {
    "1.3B": {
        "ret_steps": [
            -5.21862437e04,
            9.23041404e03,
            -5.28275948e02,
            1.36987616e01,
            -4.99875664e-02,
        ],
        "standard": [
            2.39676752e03,
            -1.31110545e03,
            2.01331979e02,
            -8.29855975e00,
            1.37887774e-01,
        ],
    },
    "14B": {
        "ret_steps": [
            -3.03318725e05,
            4.90537029e04,
            -2.65530556e03,
            5.87365115e01,
            -3.15583525e-01,
        ],
        "standard": [
            -5784.54975374,
            5449.50911966,
            -1811.16591783,
            256.27178429,
            -13.02252404,
        ],
    },
}


# Default negative prompt for Wan T2V models
WAN_DEFAULT_NEGATIVE_PROMPT = (
    "Vibrant colors, overexposed, static, blurry details, subtitles, style, artwork, painting, image, "
    "still image, overall grayish tone, worst quality, low quality, JPEG compression artifacts, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, "
    "fused fingers, motionless image, cluttered background, three legs, many people in the background, walking backward"
)

_WAN_SINGLE_TRANSFORMER_OFFLOAD_STAGES = (
    ("text_encoder",),
    ("transformer",),
)
_WAN_TWO_TRANSFORMER_OFFLOAD_STAGES = (
    ("text_encoder",),
    ("transformer",),
    ("transformer_2",),
)


@register_pipeline(
    "WanPipeline",
    hf_ids=[
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "nvidia/Wan2.2-T2V-A14B-Diffusers-FP8",
        "nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4",
    ],
    # Static per-tensor FP8 checkpoints always fuse each block's GEMM bias/GELU/FP8 outputs and
    # residual + norm + FP8 quantization, hand each FFN residual to the next block, modulate the
    # output head in one kernel, and run each VAE RMSNorm + SiLU as one kernel; these are
    # near-lossless.
    # enable_fp8_lossy_attention: on those fused blocks, also defer the FP8 self-attention output
    # rescale and run the cross-attention with a static-scale FP8 Q and FP8 output; both change
    # the numerics (opt-in).
    # fp8_cross_attention_q_amax: optional JSON of calibrated cross-attention Q maxima for
    # enable_fp8_lossy_attention (see load_cross_attention_q_amax); without it the Q scale comes
    # from the RMSNorm bound.
    # enable_fp8_block_fusions: deprecated no-op kept so earlier configs still load; the fusions
    # are always on, and setting the key logs a warning.
    defaults={
        "enable_fp8_block_fusions": None,
        "enable_fp8_lossy_attention": False,
        "fp8_cross_attention_q_amax": "",
    },
    doc="Wan 2.1 & 2.2 text-to-video family.",
    supports_nvfp4_vae=True,
)
class WanPipeline(BasePipeline):
    def __init__(self, pipeline_config):
        # Wan2.2 A14B two-stage denoising parameters
        self.transformer_2 = None
        primary_pretrained_config = pipeline_config.primary_pretrained_config
        self.boundary_ratio = getattr(primary_pretrained_config, "boundary_ratio", None)
        self.expand_timesteps = getattr(primary_pretrained_config, "expand_timesteps", False)
        # Derived model type flags
        self.is_wan22_14b = self.boundary_ratio is not None
        self.is_wan22_5b = self.expand_timesteps
        self._fp4_vae_encoder_warmup_resolutions: set[tuple[int, int]] = set()

        # Fixed latent for reproducible benchmarking (e.g. MLPerf).
        # Set TRTLLM_VIDEO_FIXED_LATENT_PATH to a .pt file containing a pre-sampled
        # noise tensor; it will be used in place of freshly sampled random latents for
        # all T2V requests. Loaded on first use: torch.load fails under MetaInitMode.
        self._fixed_latent: Optional[torch.Tensor] = None
        self._fixed_latent_path: Optional[str] = (
            os.environ.get("TRTLLM_VIDEO_FIXED_LATENT_PATH") or None
        )

        super().__init__(pipeline_config)
        # CUDA graphs capture the VSA partition/mask tensor addresses. Keep
        # their shape cache alive across requests so replay never references
        # metadata owned by a completed forward call.
        self._vsa_metadata_builder = VSAMetadataBuilder()

    def cleanup(self):
        """Release CUDA graphs before clearing captured attention state."""

        super().cleanup()
        self._vsa_metadata_builder.clear()

    def _compute_wan_timestep_embedding(self, module, timestep=None, **kwargs):
        """Compute timestep embedding for WAN transformer.

        WAN uses a condition_embedder with timesteps_proj and time_embedder layers.
        Returns timestep_proj when use_ret_steps=True (matches ret_steps coefficient
        calibration), or temb when use_ret_steps=False (standard mode).
        """
        ce = module.condition_embedder
        # The forward path receives normalized timesteps. TeaCache coefficients
        # were calibrated against WAN's raw scheduler timestep scale.
        timestep_for_embedding = timestep * self.scheduler.config.num_train_timesteps
        if timestep_for_embedding.ndim == 2:
            timestep_seq_len = timestep_for_embedding.shape[1]
            timestep_for_embedding = timestep_for_embedding.flatten()
        else:
            timestep_seq_len = None
        t_freq = ce.timesteps_proj(timestep_for_embedding)
        if timestep_seq_len is not None:
            t_freq = t_freq.unflatten(0, (-1, timestep_seq_len))

        # Cast to embedder's dtype (avoid int8 quantized layers)
        te_dtype = next(iter(ce.time_embedder.parameters())).dtype
        if t_freq.dtype != te_dtype and te_dtype != torch.int8:
            t_freq = t_freq.to(te_dtype)

        t_emb = ce.time_embedder(t_freq)

        teacache = self.pipeline_config.teacache
        if teacache is not None and teacache.use_ret_steps:
            return ce.time_proj(ce.act_fn(t_emb)).to(torch.float32)
        else:
            return t_emb.to(torch.float32)

    @property
    def dtype(self):
        return self.pipeline_config.torch_dtype

    @property
    def device(self):
        return super().device

    @property
    def transformer_components(self) -> list[str]:
        """Return list of transformer components this pipeline needs."""
        if self.transformer_2 is not None:
            return ["transformer", "transformer_2"]
        return ["transformer"]

    @property
    def default_warmup_resolutions(self):
        if self.is_wan22_5b:
            # The 720p resolution of Wan2.2 TI2V 5B model is 704x1280
            return [(704, 1280)]
        return [(480, 832), (720, 1280)]

    @property
    def default_warmup_num_frames(self):
        if self.is_wan22_5b:
            return [33, 121]
        return [33, 81]

    @property
    def default_warmup_steps(self):
        return 4 if self.is_wan22_14b else 2

    @property
    def resolution_multiple_of(self):
        patch_size = (
            self.transformer.config.patch_size
            if self.transformer is not None
            else self.transformer_2.config.patch_size
        )
        return (
            self.vae_scale_factor_spatial * patch_size[1],
            self.vae_scale_factor_spatial * patch_size[2],
        )

    def _init_transformer(self) -> None:
        logger.info("Creating WAN transformer with quantization support...")
        self.transformer = WanTransformer3DModel(
            model_config=self.pipeline_config.model_configs["transformer"]
        )

        # Wan2.2 A14B: create second transformer for two-stage denoising
        if self.is_wan22_14b:
            logger.info("Creating second transformer for Wan2.2 A14B two-stage denoising...")
            self.transformer_2 = WanTransformer3DModel(
                model_config=self.pipeline_config.model_configs["transformer_2"]
            )

    def default_offload_stages(self) -> tuple[tuple[str, ...], ...]:
        """Return WAN offload stages for the loaded transformer topology.

        Only invoked when ``cpu_offload_config.enable`` is true (the base
        class short-circuits before calling this). Stages are held in CPU
        storage while inactive and moved onto the pipeline GPU when active.
        """
        if self.transformer_2 is not None:
            return _WAN_TWO_TRANSFORMER_OFFLOAD_STAGES
        return _WAN_SINGLE_TRANSFORMER_OFFLOAD_STAGES

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
    ) -> None:
        """Load VAE, text encoder, tokenizer, and scheduler from checkpoint."""
        skip_components = skip_components or []

        if self.transformer_2 is not None and self.boundary_ratio is None:
            raise RuntimeError(
                "transformer_2 exists but boundary_ratio is not set. "
                "This indicates an inconsistent pipeline configuration."
            )

        # Detect model version
        if self.is_wan22_14b:
            logger.info("Detected Wan 2.2 A14B T2V (two-stage denoising)")
        elif self.is_wan22_5b:
            logger.info("Detected Wan 2.2 5B TI2V (single-stage denoising)")
        else:
            logger.info("Detected Wan 2.1 T2V (single-stage denoising)")

        default_vae_scale_factor_spatial = 16 if self.is_wan22_5b else 8
        self.vae_scale_factor_temporal = 4
        self.vae_scale_factor_spatial = default_vae_scale_factor_spatial

        if PipelineComponent.TOKENIZER not in skip_components:
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.TOKENIZER,
            )

        if PipelineComponent.TEXT_ENCODER not in skip_components:
            logger.info("Loading text encoder...")
            text_encoder_device = (
                torch.device("cpu")
                if PipelineComponent.TEXT_ENCODER.value in self.offloader.requested_components()
                else device
            )
            self.text_encoder = UMT5EncoderModel.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.TEXT_ENCODER,
                torch_dtype=self.pipeline_config.torch_dtype,
            ).to(text_encoder_device)

        if PipelineComponent.VAE not in skip_components:
            logger.info("Loading VAE...")
            vae_device = (
                torch.device("cpu")
                if PipelineComponent.VAE.value in self.offloader.requested_components()
                else device
            )
            self.vae = load_wan_vae(
                checkpoint_dir,
                vae_device,
                dtype=self.pipeline_config.torch_dtype,
                quant_config=self.pipeline_config.vae_conv_quant_config,
                dynamic_weight_quant=self.pipeline_config.vae_conv_dynamic_weight_quant,
                dynamic_activation_quant=self.pipeline_config.vae_conv_dynamic_activation_quant,
            )

            self.vae_scale_factor_temporal = getattr(self.vae.config, "scale_factor_temporal", 4)
            self.vae_scale_factor_spatial = getattr(
                self.vae.config,
                "scale_factor_spatial",
                default_vae_scale_factor_spatial,
            )

        if PipelineComponent.SCHEDULER not in skip_components:
            logger.info("Loading scheduler...")
            sched_cfg = FlowMatchEulerDiscreteScheduler.load_config(
                checkpoint_dir, subfolder=PipelineComponent.SCHEDULER
            )
            scheduler_class_name = sched_cfg.get("_class_name", "FlowMatchEulerDiscreteScheduler")
            if not hasattr(diffusers, scheduler_class_name):
                raise ValueError(
                    f"Scheduler '{scheduler_class_name}' not found in diffusers "
                    f"(from scheduler/scheduler_config.json '_class_name'). "
                    f"Upgrade diffusers or set '_class_name' to a known scheduler."
                )
            SchedulerClass = getattr(diffusers, scheduler_class_name)
            if issubclass(SchedulerClass, FlowMatchEulerDiscreteScheduler):
                if sched_cfg.get("shift", 1.0) == 1.0:
                    sched_cfg["shift"] = sched_cfg.get("flow_shift") or 5.0
            self.scheduler = SchedulerClass.from_config(sched_cfg)

        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)

    def load_weights(self, weights: dict) -> None:
        # Store weights for later use (in case transformer_2 is created after this call)
        self._weights_dict = weights

        has_separate_weights = "transformer" in weights and "transformer_2" in weights

        if self.transformer is not None and hasattr(self.transformer, "load_weights"):
            logger.info("Loading transformer weights...")
            transformer_weights = weights.get("transformer", weights)
            self.transformer.load_weights(transformer_weights)
            logger.info("Transformer weights loaded successfully.")

        # Wan2.2 A14B: Load weights for second transformer if it exists
        if self.transformer_2 is not None and hasattr(self.transformer_2, "load_weights"):
            logger.info("Loading transformer_2 weights for Wan2.2 A14B...")
            if not has_separate_weights:
                raise ValueError(
                    "Wan2.2 A14B model requires separate 'transformer' and 'transformer_2' weights in checkpoint, "
                    f"but only found: {list(weights.keys())}. "
                    "Two-stage denoising requires distinct weights for high-noise and low-noise transformers."
                )
            transformer_2_weights = weights["transformer_2"]
            self.transformer_2.load_weights(transformer_2_weights)
            logger.info("Transformer_2 weights loaded successfully.")

        # Cache the target dtype from model config (default: bfloat16)
        self._target_dtype = self.pipeline_config.torch_dtype

        # Set model to eval mode
        if self.transformer is not None:
            self.transformer.eval()
        if self.transformer_2 is not None:
            self.transformer_2.eval()

    def post_load_weights(self) -> None:
        super().post_load_weights()  # Calls transformer.post_load_weights() for FP8 scale transformations
        if self.transformer is not None:
            # TeaCache extractor only when using TeaCache (not Cache-DiT).
            if self.pipeline_config.cache_backend == "teacache":
                register_extractor_from_config(
                    ExtractorConfig(
                        model_class_name="WanTransformer3DModel",
                        timestep_embed_fn=self._compute_wan_timestep_embedding,
                        return_dict_default=False,  # Wan returns raw tensors, not wrapped outputs
                    )
                )

            if not self.is_wan22_14b:
                self._apply_teacache_coefficients(WAN_TEACACHE_COEFFICIENTS)

        if self.transformer_2 is not None:
            if hasattr(self.transformer_2, "post_load_weights"):
                self.transformer_2.post_load_weights()

        # When a transformer runs the opted-in static-FP8 fusions, the VAE runs each RMSNorm +
        # SiLU as one fused kernel too.
        transformers = (self.transformer, self.transformer_2)
        if getattr(self, "vae", None) is not None and any(
            getattr(t, "fp8_block_fusions_planned", False) for t in transformers if t is not None
        ):
            flagged = enable_fused_norm_silu(self.vae)
            logger.info(f"Wan VAE: fused RMSNorm + SiLU on {flagged} RMSNorm modules.")

        # Wan 2.2 TeaCache validation after both transformers' post_load_weights
        # (FP8 scales, etc.). Cache acceleration itself is enabled by the loader
        # after torch.compile (see PipelineLoader.load).
        if (
            self.transformer is not None
            and self.transformer_2 is not None
            and self.pipeline_config.cache_backend == "teacache"
        ):
            tc = self.pipeline_config.teacache
            if tc.coefficients is None or tc.coefficients_2 is None:
                raise ValueError(
                    "Wan 2.2 TeaCache requires explicit teacache.coefficients and "
                    "teacache.coefficients_2 (high-noise and low-noise stage polynomials). "
                    "There is no built-in coefficient table for Wan 2.2."
                )

    def _warmup_fp4_vae_encoder(self, height: int, width: int) -> None:
        if not self.is_wan22_5b:
            return
        resolution = (height, width)
        if resolution in self._fp4_vae_encoder_warmup_resolutions:
            return

        from .wan_vae import NVFP4WanCausalConv3d

        if not any(
            isinstance(module, NVFP4WanCausalConv3d) for module in self.vae.encoder.modules()
        ):
            return
        image = torch.zeros(
            (1, 3, 1, height, width),
            device=self.device,
            dtype=self.vae.dtype,
        )
        self.vae.encode(image)
        self._fp4_vae_encoder_warmup_resolutions.add(resolution)

    def _run_warmup_pass(self, shapes: list[tuple[int, int, int]], steps: int) -> None:
        self._fp4_vae_encoder_warmup_resolutions.clear()
        super()._run_warmup_pass(shapes, steps)

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        with torch.no_grad():
            self._warmup_fp4_vae_encoder(height, width)
            self.forward(
                prompt="warmup",
                negative_prompt="",
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=self.default_generation_params["guidance_scale"],
                seed=42,
                max_sequence_length=512,
            )

    @property
    def default_generation_params(self):
        return get_wan_default_params(
            is_wan22_14b=self.is_wan22_14b,
            is_wan22_5b=self.is_wan22_5b,
            name_or_path=getattr(self.config, "_name_or_path", ""),
            num_heads=getattr(self.config, "num_attention_heads", 40),
        )

    @property
    def extra_param_specs(self):
        return get_wan_extra_param_specs(self.is_wan22_14b)

    @property
    def ref_slot_specs(self) -> dict[str, RefSlotSpec]:
        # Only TI2V-5B takes a reference; the T2V variants declare no slot, so
        # an image request fails at preflight instead of inside forward().
        if not self.is_wan22_5b:
            return {}
        return {
            "image_reference": RefSlotSpec(
                modality="image",
                roles=[RoleSpec(role="first_frame", min=0, max=1)],
            )
        }

    def infer(self, req):
        """Run inference with request parameters."""
        extra = req.params.extra_params or {}
        # Wan 2.2 TI2V-5B takes one conditioning image if provided
        refs = req.params.image_reference
        image = refs[0].content if refs else None

        return self.forward(
            prompt=req.prompt,
            negative_prompt=req.params.negative_prompt,
            height=req.params.height,
            width=req.params.width,
            num_frames=req.params.num_frames,
            num_inference_steps=req.params.num_inference_steps,
            guidance_scale=req.params.guidance_scale,
            guidance_scale_2=extra.get("guidance_scale_2"),
            boundary_ratio=extra.get("boundary_ratio"),
            seed=req.params.seed,
            max_sequence_length=req.params.max_sequence_length,
            image=image,
        )

    @nvtx_range("WanPipeline.forward")
    @torch.no_grad()
    def forward(
        self,
        prompt: Union[str, List[str]],
        seed: int,
        negative_prompt: Optional[str] = None,
        height: int = 720,
        width: int = 1280,
        num_frames: int = 81,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        guidance_scale_2: Optional[float] = None,
        boundary_ratio: Optional[float] = None,
        max_sequence_length: int = 512,
        image: Optional[Union[PIL.Image.Image, torch.Tensor, bytes]] = None,
    ):
        pipeline_start = time.time()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()

        # WanPipeline supports I2V for Wan 2.2 TI2V-5B. Use WanImageToVideoPipeline for Wan 2.1 I2V and Wan 2.2 A14B I2V
        is_i2v = image is not None
        if is_i2v and not self.is_wan22_5b:
            raise ValueError(
                "WanPipeline only supports image conditioning for Wan 2.2 TI2V-5B. "
                "For Wan 2.1 I2V or Wan 2.2 A14B I2V, use WanImageToVideoPipeline."
            )

        # Determine batch size
        if isinstance(prompt, str):
            prompt = [prompt]
        batch_size = len(prompt)

        generator = make_noise_generator(seed, self.device)

        self.validate_resolution(height, width, num_frames)

        # Use user-provided boundary_ratio if given, otherwise fall back to model config
        boundary_ratio = boundary_ratio if boundary_ratio is not None else self.boundary_ratio

        # Validate that Wan 2.2 A14B models have boundary_ratio set
        if self.transformer_2 is not None and boundary_ratio is None:
            raise ValueError(
                "Wan 2.2 A14B models require boundary_ratio to be set. "
                "boundary_ratio was not found in model config. "
                "Please pass boundary_ratio as a parameter."
            )

        # Set default negative prompt if not provided
        if negative_prompt is None:
            negative_prompt = WAN_DEFAULT_NEGATIVE_PROMPT

        # Set model-specific defaults based on Wan version
        mode_str = "I2V" if is_i2v else "T2V"
        if self.is_wan22_14b:
            logger.info(f"Detected Wan 2.2 A14B {mode_str} (two-stage denoising)")
        elif self.is_wan22_5b:
            logger.info(f"Detected Wan 2.2 5B {mode_str} (single-stage denoising)")
        else:
            logger.info(f"Detected Wan 2.1 {mode_str} (single-stage denoising)")
        logger.info(
            f"Running {mode_str} inference "
            f"(boundary_ratio={boundary_ratio}, has_transformer_2={self.transformer_2 is not None})"
        )

        # Set model-specific defaults if not provided
        defaults = self.default_generation_params
        if num_inference_steps is None:
            num_inference_steps = defaults["num_inference_steps"]
        if guidance_scale is None:
            guidance_scale = defaults["guidance_scale"]

        if self.is_wan22_14b and guidance_scale_2 is None:
            guidance_scale_2 = guidance_scale  # Match HF: default to guidance_scale when unset

        # Validate two-stage denoising configuration
        if guidance_scale_2 is not None and boundary_ratio is None:
            logger.warning(
                "guidance_scale_2 is specified but boundary_ratio is None. "
                "guidance_scale_2 will be ignored."
                "Set boundary_ratio in config or pass as parameter to enable two-stage denoising."
            )
            guidance_scale_2 = None

        # Encode Prompt
        logger.info("Encoding prompts...")
        encode_start = time.time()
        prompt_embeds, neg_prompt_embeds = self._encode_prompt(
            prompt, negative_prompt, max_sequence_length
        )
        logger.info(f"Prompt encoding completed in {time.time() - encode_start:.2f}s")

        # Prepare Latents. Pure noise for T2V. Image-conditioned latent for Wan 2.25B I2V
        i2v_condition = None
        i2v_first_frame_mask = None
        if is_i2v:
            latents, i2v_condition, i2v_first_frame_mask = self._prepare_latents_wan22_5B_i2v(
                batch_size, image, height, width, num_frames, generator
            )
        elif (fixed_latent := self._get_fixed_latent()) is not None:
            latents = fixed_latent.to(device=self.device, dtype=self.dtype)
        else:
            latents = self._prepare_latents(batch_size, height, width, num_frames, generator)
        logger.debug(f"Latents shape: {latents.shape}")

        self.scheduler.set_timesteps(num_inference_steps, device=self.device)

        # Wan2.2 A14B: Calculate boundary timestep for two-stage denoising
        boundary_timestep = None
        if boundary_ratio is not None and self.transformer_2 is not None:
            boundary_timestep = boundary_ratio * self.scheduler.config.num_train_timesteps
            logger.info(
                f"Wan2.2 A14B two-stage denoising: boundary_timestep={boundary_timestep:.1f}, "
                f"guidance_scale={guidance_scale}, guidance_scale_2={guidance_scale_2}"
            )

        # VSA metadata is cached at pipeline scope and reused across requests.
        _attn_cfg = self.pipeline_config.primary_model_config.attention
        _sparse_cfg = getattr(_attn_cfg, "sparse_attention_config", None)
        _vsa_active = (
            getattr(_attn_cfg, "backend", "VANILLA") in ("CUTEDSL", "TRTLLM")
            and _sparse_cfg is not None
            and getattr(_sparse_cfg, "algorithm", None) == "vsa"
        )
        _vsa_builder = self._vsa_metadata_builder if _vsa_active else None
        _vsa_patch_size = tuple(getattr(self.config, "patch_size", [1, 2, 2]))  # (pT, pH, pW)
        _vsa_sparsity = _sparse_cfg.vsa_sparsity if _vsa_active else 0.0

        # Denoising with two-stage support
        # Track which model was used in last step (for logging model transitions)
        last_model_used = [None]
        _vsa_step_counter = [0]

        def forward_fn(
            latents,
            extra_stream_latents,
            step_index,
            timestep,
            encoder_hidden_states,
            extra_tensors,
        ):
            """Forward function for Wan transformer with two-stage support.

            extra_stream_latents and extra_tensors are unused for WAN (single stream, no additional embeddings).
            """

            # Extract scalar timestep
            current_t = timestep if timestep.dim() == 0 else timestep[0]

            # Select the transformer for this timestep and keep its public
            # component name paired for optional offload staging.
            transformer_component_name = "transformer"
            if boundary_timestep is not None and self.transformer_2 is not None:
                if current_t >= boundary_timestep:
                    current_model = self.transformer
                    model_name = "transformer (high-noise)"
                else:
                    current_model = self.transformer_2
                    model_name = "transformer_2 (low-noise)"
                    transformer_component_name = "transformer_2"

                # Log when switching models
                if last_model_used[0] != model_name:
                    if self.rank == 0:
                        logger.info(f"Switched to {model_name} at timestep {current_t:.1f}")
                    last_model_used[0] = model_name
            else:
                current_model = self.transformer

            # Build the Wan 2.2 TI2V-5B timestep: per-patch 2D for I2V, per-batch 1D for T2V
            if self.is_wan22_5b:
                _, ph, pw = self.transformer.config.patch_size
                if is_i2v:
                    # I2V: timestep 0 for reference image, current_t for noisy frames
                    patch_ts = i2v_first_frame_mask[0, 0, :, ::ph, ::pw] * current_t
                    timestep = patch_ts.flatten().unsqueeze(0).expand(latents.shape[0], -1)
                else:
                    # T2V: current_t is uniform across all patches, so keep the
                    # timestep 1-D per batch. The transformer broadcasts one
                    # modulation row per batch element instead of embedding
                    # batch*seq_len identical rows, and a 1-D timestep keeps
                    # TeaCache's timestep-embedding hook working (diffusers'
                    # get_timestep_embedding requires a 1-D input).
                    timestep = current_t.reshape(1).expand(latents.shape[0])

            with self.offloader.context_if_requested(transformer_component_name):
                if _vsa_active and _vsa_builder is not None:
                    # latents: [B, C, T_latent, H_latent, W_latent]
                    raw_latent_shape = (latents.shape[2], latents.shape[3], latents.shape[4])
                    vsa_metadata = _vsa_builder.build(
                        current_timestep=_vsa_step_counter[0],
                        raw_latent_shape=raw_latent_shape,
                        patch_size=_vsa_patch_size,
                        vsa_sparsity=_vsa_sparsity,
                        device=latents.device,
                    )
                    _vsa_step_counter[0] += 1
                    with set_vsa_forward_context(vsa_metadata):
                        return current_model(
                            hidden_states=latents,
                            timestep=timestep / self.scheduler.config.num_train_timesteps,
                            encoder_hidden_states=encoder_hidden_states,
                        )

                return current_model(
                    hidden_states=latents,
                    timestep=timestep / self.scheduler.config.num_train_timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                )

        # Pin reference image to latent after each scheduler step (Wan 2.2 5B I2V only).
        # post_step_fn also carries the denoise loop's side-stream latents (Cosmos3
        # denoises action/audio alongside video); Wan has none, so they pass through.
        def _pin_i2v_first_frame(x, extra_stream_latents):
            pinned = ((1 - i2v_first_frame_mask) * i2v_condition + i2v_first_frame_mask * x).to(
                self.dtype
            )
            return pinned, extra_stream_latents

        post_step_fn = _pin_i2v_first_frame if (self.is_wan22_5b and is_i2v) else None

        # Two-stage denoising: model switching in forward_fn, guidance scale switching in denoise()
        timer.mark_denoise_start()
        latents = self.denoise(
            latents=latents,
            scheduler=self.scheduler,
            prompt_embeds=prompt_embeds,
            neg_prompt_embeds=neg_prompt_embeds,
            guidance_scale=guidance_scale,
            forward_fn=forward_fn,
            guidance_scale_2=guidance_scale_2,
            boundary_timestep=boundary_timestep,
            post_step_fn=post_step_fn,
        )
        timer.mark_post_start()

        # Decode
        logger.info("Decoding video...")
        decode_start = time.time()
        video = self.decode_latents(latents, self._decode_latents)

        if self.rank == 0:
            logger.info(f"Video decoded in {time.time() - decode_start:.2f}s")
            logger.info(f"Total pipeline time: {time.time() - pipeline_start:.2f}s")

        timer.mark_end()
        return timer.fill(PipelineOutput(video=video, frame_rate=16.0))

    @nvtx_range("_encode_prompt", color="blue")
    def _encode_prompt(
        self,
        prompt: List[str],
        negative_prompt: Optional[str],
        max_sequence_length: int,
    ):
        def get_embeds(texts):
            text_inputs = self.tokenizer(
                texts,
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            input_ids = text_inputs.input_ids.to(self.device)
            attention_mask = text_inputs.attention_mask.to(self.device)

            with self.offloader.context_if_requested(PipelineComponent.TEXT_ENCODER.value):
                embeds = self.text_encoder(
                    input_ids, attention_mask=attention_mask
                ).last_hidden_state
            embeds = embeds.to(self.dtype)

            # Zero-out padded tokens based on mask
            seq_lens = attention_mask.gt(0).sum(dim=1).long()
            cleaned_embeds = []
            for u, v in zip(embeds, seq_lens):
                real_content = u[:v]
                pad_len = max_sequence_length - real_content.size(0)
                if pad_len > 0:
                    padded = torch.cat(
                        [real_content, real_content.new_zeros(pad_len, real_content.size(1))]
                    )
                else:
                    padded = real_content
                cleaned_embeds.append(padded)

            return torch.stack(cleaned_embeds, dim=0)

        prompt_embeds = get_embeds(prompt)

        if negative_prompt is None:
            negative_prompt = ""

        neg_prompt = [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
        if len(neg_prompt) == 1 and len(prompt) > 1:
            neg_prompt = neg_prompt * len(prompt)

        neg_embeds = get_embeds(neg_prompt)

        return prompt_embeds, neg_embeds

    def _get_fixed_latent(self) -> Optional[torch.Tensor]:
        """Fixed latent, loaded on first use; subclasses must call this."""
        if self._fixed_latent is None and self._fixed_latent_path is not None:
            self._fixed_latent = torch.load(self._fixed_latent_path, weights_only=True)
            logger.warning(
                f"Loaded fixed latent from {self._fixed_latent_path}, "
                f"shape={self._fixed_latent.shape}"
            )
        return self._fixed_latent

    @nvtx_range("_prepare_latents", color="blue")
    def _prepare_latents(
        self,
        batch_size: int,
        height: int,
        width: int,
        num_frames: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Prepare random latents for video generation."""
        num_channels_latents = getattr(self.transformer.config, "in_channels", 16)
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1

        shape = (
            batch_size,
            num_channels_latents,
            num_latent_frames,
            height // self.vae_scale_factor_spatial,
            width // self.vae_scale_factor_spatial,
        )

        return randn_tensor(shape, generator=generator, device=self.device, dtype=self.dtype)

    # Adapted from diffusers.pipelines.wan.pipeline_wan_i2v
    # https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/wan/pipeline_wan_i2v.py
    @nvtx_range("_prepare_latents_wan22_5B_i2v", color="blue")
    def _prepare_latents_wan22_5B_i2v(
        self,
        batch_size: int,
        image: Union[PIL.Image.Image, torch.Tensor, bytes],
        height: int,
        width: int,
        num_frames: int,
        generator: torch.Generator,
    ):
        """Prepare latents with first-frame image conditioning for Wan 2.2 TI2V-5B.

        Returns (latents, latent_condition, first_frame_mask). The 5B model blends the
        image into the first frame in-channel (no mask channel concat) and uses a
        mask-aware timestep during denoising.
        """
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        latent_height = height // self.vae_scale_factor_spatial
        latent_width = width // self.vae_scale_factor_spatial

        num_channels_latents = getattr(self.transformer.config, "in_channels", 48)
        shape = (batch_size, num_channels_latents, num_latent_frames, latent_height, latent_width)
        latents = randn_tensor(shape, generator=generator, device=self.device, dtype=self.dtype)

        # Load and preprocess image
        if isinstance(image, bytes):
            image = PIL.Image.open(BytesIO(image)).convert("RGB")
        image = (
            self.video_processor.preprocess(image, height=height, width=width)
            .to(self.device, dtype=self.vae.dtype)
            .unsqueeze(2)
        )

        # Encode video condition through VAE
        with self.offloader.context_if_requested(PipelineComponent.VAE.value):
            latent_condition = retrieve_latents(self.vae.encode(image), sample_mode="argmax").to(
                self.dtype
            )
        if batch_size > 1:
            latent_condition = latent_condition.repeat(batch_size, 1, 1, 1, 1)

        # Normalize latents to match diffusion model's latent space
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(
            1, self.vae.config.z_dim, 1, 1, 1
        ).to(latents.device, latents.dtype)
        latent_condition = (latent_condition - latents_mean) * latents_std

        # Create first-frame mask
        first_frame_mask = torch.ones(
            1,
            1,
            num_latent_frames,
            latent_height,
            latent_width,
            dtype=self.dtype,
            device=self.device,
        )
        first_frame_mask[:, :, 0] = 0

        # Blend latent condition into latents
        latents = (1 - first_frame_mask) * latent_condition + first_frame_mask * latents

        return latents, latent_condition, first_frame_mask

    @nvtx_range("_decode_latents", color="blue")
    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents to video tensor."""
        latents = latents.to(self.vae.dtype)

        # Denormalization
        if hasattr(self.vae.config, "latents_mean") and hasattr(self.vae.config, "latents_std"):
            if not hasattr(self, "_latents_mean"):
                self._latents_mean = (
                    torch.tensor(self.vae.config.latents_mean)
                    .view(1, -1, 1, 1, 1)
                    .to(self.device, self.vae.dtype)
                )
                self._latents_std = (
                    torch.tensor(self.vae.config.latents_std)
                    .view(1, -1, 1, 1, 1)
                    .to(self.device, self.vae.dtype)
                )
            latents = (latents * self._latents_std) + self._latents_mean
        else:
            scaling_factor = self.vae.config.get("scaling_factor", 1.0)
            latents = latents / scaling_factor

        # VAE decode: returns (B, C, T, H, W)
        with self.offloader.context_if_requested(PipelineComponent.VAE.value):
            video = self.vae.decode(latents, return_dict=False)[0]

        # Post-process video tensor: (B, C, T, H, W) -> (B, T, H, W, C)
        video = postprocess_video_tensor(video)

        return video
