# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen-Image text-to-image pipeline.

Ports the denoise loop, Qwen2.5-VL text encoding, FlowMatchEuler
sampling, and VAE decode from ``diffusers.QwenImagePipeline`` onto the
TensorRT-LLM VisualGen executor. The transformer backbone is our port
from ``transformer_qwen_image.py``.

Non-transformer components (VAE, text encoder, tokenizer, scheduler)
are loaded directly from the HF checkpoint using diffusers/transformers.
"""

import time
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from tensorrt_llm._torch.visual_gen.batching import BatchInfo, randn_tensor_for_batch
from tensorrt_llm._torch.visual_gen.cache.teacache import (
    ExtractorConfig,
    register_extractor_from_config,
)
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.utils import make_noise_generator
from tensorrt_llm.logger import logger

from .request_batch import QwenImageBatchLayout, collate_prompt_encodings
from .transformer_qwen_image import QwenImageTransformer2DModel

# TeaCache polynomial coefficients for Qwen-Image.
# Reference: https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/diffusion/cache/teacache/config.py#L30
QWEN_IMAGE_TEACACHE_COEFFICIENTS = {
    "qwen": [
        -4.50000000e02,
        2.80000000e02,
        -4.50000000e01,
        3.20000000e00,
        -2.00000000e-02,
    ],
}

# ``self.prompt_template_encode`` from diffusers.QwenImagePipeline.
_PROMPT_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, "
    "size, texture, quantity, text, spatial relationships of the objects and "
    "background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
_PROMPT_TEMPLATE_START_IDX = 34  # tokens to drop before the user prompt


def _calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    """Dynamic mu shift for FlowMatchEulerDiscreteScheduler.

    Identical formula to diffusers' ``pipeline_qwenimage.calculate_shift``.
    """
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


_DEFAULT_GENERATION_PARAMS = {
    "height": 1328,
    "width": 1328,
    "num_inference_steps": 50,
    "guidance_scale": 4.0,
    "max_sequence_length": 1024,
}


@register_pipeline("QwenImagePipeline")
class QwenImagePipeline(BasePipeline):
    """Qwen-Image text-to-image pipeline.

    References:
        - Model card: https://huggingface.co/Qwen/Qwen-Image
        - Tech report: https://arxiv.org/abs/2508.02324
        - diffusers: ``diffusers.pipelines.qwenimage.pipeline_qwenimage``
    """

    # Older releases of TensorRT-LLM read a class-level
    # ``DEFAULT_GENERATION_PARAMS`` dict; newer releases read a
    # ``default_generation_params`` property. Expose both so we work on
    # either version.
    DEFAULT_GENERATION_PARAMS = _DEFAULT_GENERATION_PARAMS

    def __init__(self, pipeline_config):
        super().__init__(pipeline_config)
        # Qwen-Image uses 8x VAE downsample + 2x2 patch packing. Both
        # scheduler and image-prep assume a latent grid divisible by
        # (vae_scale_factor * 2 == 16). vae_scale_factor is updated by
        # load_standard_components() once the VAE is loaded.
        self.vae_scale_factor = 8
        self.tokenizer_max_length = 1024
        self._logged_cfg_disabled_parallel_warning = False

    @property
    def dtype(self):
        return self.pipeline_config.torch_dtype

    @property
    def supports_dynamic_batching(self) -> bool:
        config = self.pipeline_config
        return (
            config.mapping.world_size == 1
            and config.attention.backend == "VANILLA"
            and config.quant_config.quant_algo is None
            and not config.quant_config_dict
            and not config.dynamic_weight_quant
            and not self.scheduler.config.get("stochastic_sampling", False)
        )

    @property
    def _dynamic_batching_active(self) -> bool:
        return (
            self.pipeline_config.batching.max_batch_size > 1
            and self.pipeline_config.cache is None
            and self.scheduler is not None
            and self.supports_dynamic_batching
        )

    def _torch_compile_options(self) -> dict[str, str | int | bool] | None:
        if self._dynamic_batching_active:
            return {"batch_invariant": True}
        return None

    @property
    def device(self):
        if self.transformer is not None:
            return next(self.transformer.parameters()).device
        return torch.device("cuda:0")

    # ------------------------------------------------------------------
    # Warmup / resolution constraints.
    # ------------------------------------------------------------------
    @property
    def default_warmup_resolutions(self) -> List[Tuple[int, int]]:
        return [(1328, 1328)]

    @property
    def default_warmup_num_frames(self) -> List[int]:
        return [1]

    def warmup_cache_key(self, height: int, width: int, **kwargs) -> tuple:
        return (height, width)

    @property
    def resolution_multiple_of(self) -> Tuple[int, int]:
        # VAE scale factor * 2 for the 2x2 patch packing. The default
        # vae_scale_factor (8) gives 16. If the VAE is loaded and reports
        # a different compression ratio, ``load_standard_components``
        # updates ``self.vae_scale_factor``.
        return (self.vae_scale_factor * 2, self.vae_scale_factor * 2)

    # ------------------------------------------------------------------
    # Component initialisation.
    # ------------------------------------------------------------------
    def _init_transformer(self) -> None:
        logger.info("Creating Qwen-Image transformer")
        model_config = self.pipeline_config.model_configs["transformer"]
        # ``pretrained_config`` is populated from
        # ``<ckpt>/transformer/config.json``. Read the fields we care
        # about with defaults matching the Qwen-Image 20B reference model.
        pretrained = getattr(model_config, "pretrained_config", None)

        def _cfg(name: str, default):
            if pretrained is None:
                return default
            if isinstance(pretrained, dict):
                return pretrained.get(name, default)
            return getattr(pretrained, name, default)

        self.transformer = QwenImageTransformer2DModel(
            model_config=model_config,
            patch_size=_cfg("patch_size", 2),
            in_channels=_cfg("in_channels", 64),
            out_channels=_cfg("out_channels", 16),
            num_layers=_cfg("num_layers", 60),
            attention_head_dim=_cfg("attention_head_dim", 128),
            num_attention_heads=_cfg("num_attention_heads", 24),
            joint_attention_dim=_cfg("joint_attention_dim", 3584),
            axes_dims_rope=tuple(_cfg("axes_dims_rope", (16, 56, 56))),
        )

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """Run a single warmup forward with dummy inputs.

        Following FLUX's pattern: short denoise through the real
        ``forward`` path so CUDA graphs / torch.compile / VAE kernels
        all get triggered with the runtime shape.
        """
        vgm = self.pipeline_config.visual_gen_mapping
        cfg_size = vgm.cfg_size if vgm else 1
        warmup_cfg_scale = 4.0 if cfg_size > 1 else 1.0
        with torch.no_grad():
            self.forward(
                prompt="warmup",
                height=height,
                width=width,
                num_inference_steps=max(steps, 2),
                negative_prompt_cfg_scale=warmup_cfg_scale,
                seed=42,
                max_sequence_length=64,
            )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
    ) -> None:
        skip_components = skip_components or []

        try:
            from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "Qwen-Image requires diffusers with AutoencoderKLQwenImage "
                "(`pip install -U diffusers`)."
            ) from e

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "Qwen-Image requires transformers with Qwen2_5_VL* (`pip install -U transformers`)."
            ) from e

        if PipelineComponent.TOKENIZER not in skip_components:
            logger.info("Loading Qwen2 tokenizer...")
            self.tokenizer = Qwen2Tokenizer.from_pretrained(
                checkpoint_dir, subfolder=PipelineComponent.TOKENIZER
            )

        if PipelineComponent.TEXT_ENCODER not in skip_components:
            logger.info("Loading Qwen2.5-VL text encoder...")
            self.text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.TEXT_ENCODER,
                torch_dtype=self.pipeline_config.torch_dtype,
            ).to(device)

        if PipelineComponent.VAE not in skip_components:
            logger.info("Loading Qwen-Image VAE...")
            self.vae = AutoencoderKLQwenImage.from_pretrained(
                checkpoint_dir,
                subfolder=PipelineComponent.VAE,
                torch_dtype=torch.bfloat16,
            ).to(device)
            # Qwen-Image VAE has a ``temperal_downsample`` list (sic --
            # typo in diffusers source); vae_scale_factor = 2**len(it).
            temperal_downsample = getattr(self.vae, "temperal_downsample", [1, 1, 1])
            self.vae_scale_factor = 2 ** len(temperal_downsample)

        if PipelineComponent.SCHEDULER not in skip_components:
            logger.info("Loading Qwen-Image scheduler...")
            self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                checkpoint_dir, subfolder=PipelineComponent.SCHEDULER
            )

        self.default_height = 1328
        self.default_width = 1328
        self.max_sequence_length = 1024

    def load_weights(self, weights: dict) -> None:
        if self.transformer is not None:
            transformer_weights = weights.get("transformer", weights)
            self.transformer.load_weights(transformer_weights)
            # PipelineLoader materialises some MetaInit tensors as fp32 by
            # default. Cast only non-quantized tensors so FP8/NVFP4 weights
            # and FP32 scales keep the dtypes created by Linear.load_weights().
            self.transformer.to_inference_dtype().eval()
        self._target_dtype = self.pipeline_config.torch_dtype

    @staticmethod
    def _compute_qwen_image_timestep_embedding(module, hidden_states=None, timestep=None, **kwargs):
        """Compute modulated timestep embedding for TeaCache distance calculation.

        Mirrors the first three steps of QwenImageTransformer2DModel.forward():
        project image tokens → cast dtype → compute time_text_embed (temb).
        """
        hidden_states = module.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)
        return module.time_text_embed(timestep, hidden_states)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if self.transformer is not None:
            assert isinstance(self.transformer, QwenImageTransformer2DModel)
            self.transformer.set_batch_invariant_compile(self._dynamic_batching_active)
            register_extractor_from_config(
                ExtractorConfig(
                    model_class_name="QwenImageTransformer2DModel",
                    timestep_embed_fn=self._compute_qwen_image_timestep_embedding,
                    forward_params=[
                        "hidden_states",
                        "encoder_hidden_states",
                        "encoder_hidden_states_mask",
                        "timestep",
                        "img_shapes",
                        "txt_seq_lens",
                        "return_dict",
                    ],
                    return_dict_default=False,
                )
            )
            self._apply_teacache_coefficients(QWEN_IMAGE_TEACACHE_COEFFICIENTS)

    # ------------------------------------------------------------------
    # Prompt encoding (Qwen2.5-VL chat template).
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_masked_hidden(
        hidden_states: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        return torch.split(selected, valid_lengths.tolist(), dim=0)

    def _encode_prompt(
        self,
        prompt: List[str],
        device: torch.device,
        max_sequence_length: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode a list of prompts via Qwen2.5-VL + chat template.

        Returns:
            prompt_embeds: ``(B, S, 3584)`` in transformer dtype.
            prompt_embeds_mask: Optional ``(B, S)`` mask. ``None`` means all tokens are valid.
        """
        drop_idx = _PROMPT_TEMPLATE_START_IDX
        txt = [_PROMPT_TEMPLATE.format(e) for e in prompt]
        tok = self.tokenizer(
            txt,
            max_length=self.tokenizer_max_length + drop_idx,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        token_mask = tok.attention_mask.bool()
        valid_lengths = token_mask.sum(dim=1).tolist()
        token_indices = token_mask.flatten().nonzero(as_tuple=True)[0].to(device)
        tok = tok.to(device)

        encoder_outputs = self.text_encoder(
            input_ids=tok.input_ids,
            attention_mask=tok.attention_mask,
            output_hidden_states=True,
        )
        hidden_states = encoder_outputs.hidden_states[-1]

        selected = hidden_states.flatten(0, 1).index_select(0, token_indices)
        split_hidden = torch.split(selected, valid_lengths, dim=0)
        split_hidden = [h[drop_idx:] for h in split_hidden]
        attn_masks = [torch.ones(h.size(0), dtype=torch.long, device="cpu") for h in split_hidden]
        max_len = max(h.size(0) for h in split_hidden)
        prompt_embeds = torch.stack(
            [torch.cat([h, h.new_zeros(max_len - h.size(0), h.size(1))]) for h in split_hidden]
        )
        prompt_embeds_mask = torch.stack(
            [torch.cat([m, m.new_zeros(max_len - m.size(0))]) for m in attn_masks]
        )

        # Clamp to user's max.
        prompt_embeds = prompt_embeds[:, :max_sequence_length]
        prompt_embeds_mask = prompt_embeds_mask[:, :max_sequence_length]
        prompt_embeds = prompt_embeds.to(dtype=self.dtype, device=device)
        if prompt_embeds_mask.bool().all():
            return prompt_embeds, None
        return prompt_embeds, prompt_embeds_mask.to(device)

    def _encode_prompt_for_requests(
        self,
        prompt: list[str],
        device: torch.device,
        max_sequence_length: int,
        batch_info: BatchInfo | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, QwenImageBatchLayout | None]:
        if batch_info is None:
            embeds, mask = self._encode_prompt(prompt, device, max_sequence_length)
            return embeds, mask, None
        if sum(batch_info.sample_counts) != len(prompt):
            raise ValueError("Qwen batch sample counts do not match the expanded prompts")
        encodings = []
        offset = 0
        for count in batch_info.sample_counts:
            encodings.append(
                self._encode_prompt(prompt[offset : offset + count], device, max_sequence_length)
            )
            offset += count
        return collate_prompt_encodings(encodings, batch_info.sample_counts)

    # ------------------------------------------------------------------
    # Latent prep / packing (identical shape to FLUX).
    # ------------------------------------------------------------------
    @staticmethod
    def _pack_latents(
        latents: torch.Tensor,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        return latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

    @staticmethod
    def _unpack_latents(
        latents: torch.Tensor, height: int, width: int, vae_scale_factor: int
    ) -> torch.Tensor:
        batch_size, _, channels = latents.shape
        h = 2 * (int(height) // (vae_scale_factor * 2))
        w = 2 * (int(width) // (vae_scale_factor * 2))

        latents = latents.view(batch_size, h // 2, w // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        # Qwen-Image VAE decode expects a frame dim (3D VAE), so emit
        # (B, C, 1, H, W).
        return latents.reshape(batch_size, channels // 4, 1, h, w)

    def _prepare_latents(
        self,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[torch.Generator],
        batch_info: BatchInfo | None = None,
    ) -> torch.Tensor:
        h = 2 * (int(height) // (self.vae_scale_factor * 2))
        w = 2 * (int(width) // (self.vae_scale_factor * 2))
        shape = (batch_size, 1, num_channels_latents, h, w)
        latents = randn_tensor_for_batch(
            shape, generator=generator, device=device, dtype=dtype, batch_info=batch_info
        )
        return self._pack_latents(latents, batch_size, num_channels_latents, h, w)

    def _decode_latents(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = latents.to(self.vae.dtype)

        z_dim = self.vae.config.z_dim
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, z_dim, 1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents = latents / latents_std + latents_mean
        image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]

        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
        image = (image * 255).round().to(torch.uint8)
        return image

    # ------------------------------------------------------------------
    # Inference entry points.
    # ------------------------------------------------------------------
    @property
    def default_generation_params(self) -> dict:
        return dict(_DEFAULT_GENERATION_PARAMS)

    @staticmethod
    def _normalize_negative_prompt(
        negative_prompt: Optional[Union[str, List[str]]], batch_size: int
    ) -> List[str]:
        if negative_prompt is None:
            return [""] * batch_size
        if isinstance(negative_prompt, str):
            return [negative_prompt] * batch_size

        negative_prompt = list(negative_prompt)
        if len(negative_prompt) == 1 and batch_size != 1:
            return negative_prompt * batch_size
        if len(negative_prompt) != batch_size:
            raise ValueError(
                "negative_prompt must be a string, a singleton list, "
                "or a list with the same length as prompt"
            )
        return negative_prompt

    @staticmethod
    def _select_cfg_inputs(
        cfg_rank: int,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        neg_prompt_embeds: torch.Tensor,
        neg_prompt_embeds_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cfg_rank == 0:
            return prompt_embeds, prompt_embeds_mask
        return neg_prompt_embeds, neg_prompt_embeds_mask

    @staticmethod
    def _combine_negative_prompt_cfg(
        noise_pred: torch.Tensor, neg_noise_pred: torch.Tensor, cfg_scale: float
    ) -> torch.Tensor:
        comb = neg_noise_pred + cfg_scale * (noise_pred - neg_noise_pred)
        cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
        noise_norm = torch.norm(comb, dim=-1, keepdim=True)
        return comb * (cond_norm / noise_norm)

    def _cfg_parallel_state(
        self, use_negative_prompt_cfg: bool
    ) -> Tuple[bool, int, int, Optional[ProcessGroup]]:
        vgm = self.pipeline_config.visual_gen_mapping
        cfg_size = vgm.cfg_size if vgm else 1
        cfg_rank = vgm.cfg_rank if vgm else 0
        cfg_pg = vgm.cfg_group if vgm else None
        do_cfg_parallel = use_negative_prompt_cfg and cfg_size > 1
        if (
            cfg_size > 1
            and not use_negative_prompt_cfg
            and cfg_rank == 0
            and not getattr(self, "_logged_cfg_disabled_parallel_warning", False)
        ):
            logger.warning(
                "Qwen-Image configured with cfg_size=%d but negative-prompt CFG is disabled; "
                "CFG-parallel ranks will redundantly compute the same request path.",
                cfg_size,
            )
            self._logged_cfg_disabled_parallel_warning = True
        if do_cfg_parallel:
            if cfg_size != 2:
                raise ValueError(
                    f"Qwen-Image CFG parallel only supports cfg_size=2 "
                    f"(cond/uncond), got cfg_size={cfg_size}"
                )
            if not dist.is_initialized():
                raise RuntimeError("Qwen-Image CFG parallel requires torch.distributed")
            if cfg_rank == 0:
                logger.info("CFG parallel: cfg_size=2")
        return do_cfg_parallel, cfg_size, cfg_rank, cfg_pg

    def infer(self, req):
        # Fan out by num_images_per_prompt so ``n > 1`` produces multiple
        # images in a single batched forward. Qwen-Image supports this
        # naturally via the batch dim of its transformer.
        params = req.params
        num_per = params.num_images_per_prompt or 1
        base_prompts = req.prompt if isinstance(req.prompt, list) else [req.prompt]
        prompts = [p for p in base_prompts for _ in range(num_per)]
        negative = params.negative_prompt
        if negative is not None:
            negatives = negative if isinstance(negative, list) else [negative]
            if len(negatives) == 1:
                negatives = negatives * len(base_prompts)
            elif len(negatives) != len(base_prompts):
                raise ValueError(
                    "negative_prompt must be a string, a singleton list, "
                    "or a list with the same length as prompt"
                )
            negative = [n for n in negatives for _ in range(num_per)]

        return self.forward(
            prompt=prompts,
            negative_prompt=negative,
            height=params.height,
            width=params.width,
            num_inference_steps=params.num_inference_steps,
            negative_prompt_cfg_scale=params.guidance_scale,
            seed=params.seed,
            max_sequence_length=params.max_sequence_length,
            _batch_info=getattr(req, "batch_info", None),
        )

    @torch.inference_mode()
    def forward(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: int = 1328,
        width: int = 1328,
        num_inference_steps: int = 50,
        negative_prompt_cfg_scale: float = 4.0,
        seed: int = 42,
        max_sequence_length: int = 1024,
        sigmas: Optional[list] = None,
        _batch_info: BatchInfo | None = None,
    ) -> PipelineOutput:
        """Text-to-image generation.

        Implementation mirrors ``diffusers.QwenImagePipeline.__call__``
        with the FlowMatchEuler sampler and negative-prompt CFG.
        """
        pipeline_start = time.time()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()

        if isinstance(prompt, str):
            prompt = [prompt]
        batch_size = len(prompt)

        use_negative_prompt_cfg = negative_prompt_cfg_scale > 1.0
        do_cfg_parallel, cfg_size, cfg_rank, cfg_pg = self._cfg_parallel_state(
            use_negative_prompt_cfg
        )

        device = self.device
        generator = make_noise_generator(seed, device)

        # Text encoding.
        logger.info("Encoding prompt...")
        prompt_embeds, prompt_embeds_mask, prompt_batch = self._encode_prompt_for_requests(
            prompt, device, max_sequence_length, _batch_info
        )
        prompt_batch_kwargs = {"request_batch": prompt_batch} if prompt_batch is not None else {}
        neg_prompt_embeds = neg_prompt_embeds_mask = None
        neg_batch_kwargs = {}
        if use_negative_prompt_cfg:
            negative_prompt = self._normalize_negative_prompt(negative_prompt, batch_size)
            neg_prompt_embeds, neg_prompt_embeds_mask, neg_batch = self._encode_prompt_for_requests(
                negative_prompt, device, max_sequence_length, _batch_info
            )
            if neg_batch is not None:
                neg_batch_kwargs = {"request_batch": neg_batch}

        # Latents.
        num_channels_latents = self.transformer.in_channels // 4  # 16
        latents = self._prepare_latents(
            batch_size,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            batch_info=_batch_info,
        )
        # img_shapes: list-of-list-of-(frame, h_patch, w_patch), one per batch item.
        img_shapes = [
            [
                (
                    1,
                    height // self.vae_scale_factor // 2,
                    width // self.vae_scale_factor // 2,
                )
            ]
        ] * batch_size

        # Timesteps with dynamic shift.
        sigmas_np = (
            sigmas
            if sigmas is not None
            else np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        )
        image_seq_len = latents.shape[1]
        mu = _calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(sigmas=sigmas_np, device=device, mu=mu)
        timesteps = self.scheduler.timesteps
        self.scheduler.set_begin_index(0)

        # Denoise loop.
        timer.mark_denoise_start()
        logger.info("Denoising (%d steps)...", len(timesteps))
        cuda_graph_enabled = self.pipeline_config.cuda_graph.enable

        cache_acc = getattr(self, "cache_accelerator", None)
        # Cache-DiT counts steps by call parity when enable_separate_cfg=True.
        # Sequential non-parallel CFG makes 2 transformer calls per step; all
        # other modes make 1. Pass the actual count so the step counter is correct.
        if cache_acc is not None and cache_acc.is_enabled():
            separate_cfg = use_negative_prompt_cfg and not do_cfg_parallel
            cache_acc.refresh(len(timesteps), separate_cfg=separate_cfg)

        for i, t in self._profile_denoise_steps(timesteps):
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            if do_cfg_parallel:
                if cache_acc is not None:
                    self.transformer._cache_branch = "cond" if cfg_rank == 0 else "uncond"
                local_embeds, local_mask = self._select_cfg_inputs(
                    cfg_rank,
                    prompt_embeds,
                    prompt_embeds_mask,
                    neg_prompt_embeds,
                    neg_prompt_embeds_mask,
                )
                noise_pred_local = self.transformer(
                    hidden_states=latents,
                    timestep=timestep / 1000,
                    encoder_hidden_states_mask=local_mask,
                    encoder_hidden_states=local_embeds,
                    img_shapes=img_shapes,
                    return_dict=False,
                    **(prompt_batch_kwargs if cfg_rank == 0 else neg_batch_kwargs),
                )[0].contiguous()
                gather_list = [torch.empty_like(noise_pred_local) for _ in range(cfg_size)]
                dist.all_gather(gather_list, noise_pred_local, group=cfg_pg)
                noise_pred = self._combine_negative_prompt_cfg(
                    gather_list[0], gather_list[1], negative_prompt_cfg_scale
                )
            else:
                if cache_acc is not None:
                    self.transformer._cache_branch = None
                noise_pred = self.transformer(
                    hidden_states=latents,
                    timestep=timestep / 1000,
                    encoder_hidden_states_mask=prompt_embeds_mask,
                    encoder_hidden_states=prompt_embeds,
                    img_shapes=img_shapes,
                    return_dict=False,
                    **prompt_batch_kwargs,
                )[0]

                if use_negative_prompt_cfg:
                    if cuda_graph_enabled:
                        # CUDA graph outputs are graph-owned buffers; the negative CFG
                        # replay may reuse the same pool before guidance consumes this one.
                        noise_pred = noise_pred.clone()
                    if cache_acc is not None:
                        self.transformer._cache_branch = "uncond"
                    neg_noise_pred = self.transformer(
                        hidden_states=latents,
                        timestep=timestep / 1000,
                        encoder_hidden_states_mask=neg_prompt_embeds_mask,
                        encoder_hidden_states=neg_prompt_embeds,
                        img_shapes=img_shapes,
                        return_dict=False,
                        **neg_batch_kwargs,
                    )[0]
                    if cache_acc is not None:
                        self.transformer._cache_branch = None
                    noise_pred = self._combine_negative_prompt_cfg(
                        noise_pred, neg_noise_pred, negative_prompt_cfg_scale
                    )

            latents_dtype = latents.dtype
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if latents.dtype != latents_dtype:
                latents = latents.to(latents_dtype)

        if getattr(self, "rank", 0) == 0:
            if cache_acc is not None and cache_acc.is_enabled():
                stats = cache_acc.get_stats()
                if stats:
                    if self.pipeline_config.cache_backend == "cache_dit":
                        logger.info(f"Cache-DiT stats: {stats}")
                    elif self.pipeline_config.cache_backend == "teacache":
                        if "hit_rate" in stats:
                            logger.info(
                                f"TeaCache: {stats['hit_rate']:.1%} hit rate "
                                f"({stats['cached']}/{stats['total']} steps)"
                            )

        timer.mark_post_start()
        logger.info("Decoding...")
        image = self._decode_latents(latents, height, width)

        if getattr(self, "rank", 0) == 0:
            logger.info(f"Pipeline total: {time.time() - pipeline_start:.2f}s")

        timer.mark_end()
        return timer.fill(PipelineOutput(image=image))
