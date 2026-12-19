# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 Qwen-Image Team, The HuggingFace Team
"""Qwen-Image 2.1 TRTLLM VisualGen pipeline.

The runtime entrypoint is TRTLLM-owned and does not import the upstream
Diffusers pipeline, transformer, UNet/DiT or attention components.  The image
VAE may use the exact Diffusers ``AutoencoderKLQwenImage21`` as a declared
fallback until a native TRTLLM VAE port is available; the fallback is scoped to
VAE encode/decode only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from diffusers.utils.torch_utils import randn_tensor

from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.utils import make_noise_generator
from tensorrt_llm.logger import logger

from ..qwen_image.pipeline_qwen_image import QwenImagePipeline
from .config import DEFAULT_NUM_INFERENCE_STEPS
from .ops import (
    QwenImage21FlowMatchEulerScheduler,
    append_target_slots,
    calculate_shift,
    pack_latents,
    unpack_latents,
)
from .transformer_qwen_image_21 import QwenImage21KVCache, QwenImage21Transformer2DModel

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest
    from tensorrt_llm._torch.visual_gen.offloading import OffloadPipelineStage

_QWEN_IMAGE_21_DEFAULT_GENERATION_PARAMS = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": DEFAULT_NUM_INFERENCE_STEPS,
    "guidance_scale": 1.0,
    "max_sequence_length": 4096,
}


class QwenImage21RequestError(ValueError):
    """Invalid request content, distinct from internal model failures."""


def _resolve_qwen_image_21_vae_fallback() -> tuple[type, str]:
    """Resolve the declared Diffusers Qwen-Image-2.1 image-VAE fallback.

    Qwen-Image 2.1 checkpoints declare ``AutoencoderKLQwenImage21`` in
    ``vae/config.json`` and store 64-channel 2.1-specific residual VAE weights.
    Older Diffusers releases expose ``AutoencoderKLQwenImage`` for Qwen-Image
    1.x, but that class has a different default architecture (for example a
    16-channel latent VAE) and cannot load the 2.1 checkpoint safely.  Do not
    silently fall back to that alias: using the wrong VAE architecture fails at
    load time or produces invalid decoded media.  The run manifest declares only
    the exact 2.1 image-VAE fallback, so runtime must require that symbol.
    """

    import diffusers

    vae_cls = getattr(diffusers, "AutoencoderKLQwenImage21", None)
    if vae_cls is None:
        raise ImportError(
            "Qwen-Image 2.1 VAE fallback requires a Diffusers build exposing "
            "AutoencoderKLQwenImage21. The older AutoencoderKLQwenImage alias "
            "is not architecture-compatible with Qwen-Image-2.1 checkpoints."
        )
    return vae_cls, "diffusers.AutoencoderKLQwenImage21"


@register_pipeline(
    "QwenImage21Pipeline",
    hf_ids=["Qwen/Qwen-Image-2.1"],
    defaults={},
    download_patterns=[
        "model_index.json",
        "processor/*",
        "scheduler/*",
        "text_encoder/*",
        "transformer/*",
        "vae/*",
    ],
    doc="Qwen-Image 2.1 text-to-image generation.",
)
class QwenImage21Pipeline(QwenImagePipeline):
    """TRTLLM-owned Qwen-Image 2.1 VisualGen pipeline entrypoint."""

    DEFAULT_GENERATION_PARAMS = _QWEN_IMAGE_21_DEFAULT_GENERATION_PARAMS
    transformer_class = QwenImage21Transformer2DModel
    kv_cache_class = QwenImage21KVCache
    scheduler_class = QwenImage21FlowMatchEulerScheduler
    default_num_inference_steps = DEFAULT_NUM_INFERENCE_STEPS
    # infer() does not yet consume per-request seeds from batch_info.
    supports_dynamic_batching = False
    vae_scale_factor = 16
    latent_channels = 64
    supports_image_edit = False
    derive_output_size_from_reference = False
    sys_prompt = "Comprehend and analyze the provided prompt."
    prompt_template_t2i = (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{{}}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        if pipeline_config.cache_backend is not None:
            raise ValueError("Qwen-Image 2.1 does not support cache_backend.")
        if pipeline_config.cpu_offload_config.enable:
            raise ValueError("Qwen-Image 2.1 does not support cpu_offload_config.enable.")
        if pipeline_config.cuda_graph.enable:
            raise ValueError("Qwen-Image 2.1 does not support cuda_graph_config.enable.")
        parallel = pipeline_config.parallel
        for field in ("ulysses_size", "ring_size", "tp_size", "text_encoder_tp_size"):
            if getattr(parallel, field) > 1:
                raise ValueError(f"Qwen-Image 2.1 does not support parallel_config.{field} > 1.")
        if parallel.attn2d_size != (1, 1):
            raise ValueError("Qwen-Image 2.1 does not support parallel_config.attn2d_size.")
        attention = pipeline_config.attention
        if attention.backend != "VANILLA":
            raise ValueError("Qwen-Image 2.1 requires attention_config.backend=VANILLA.")
        for field in ("quant_attention_config", "sparse_attention_config"):
            if getattr(attention, field) is not None:
                raise ValueError(f"Qwen-Image 2.1 does not support attention_config.{field}.")
        super().__init__(pipeline_config)
        self.vae_scale_factor = 16
        self.latent_channels = 64
        self.tokenizer_max_length = 4096
        self.default_height = 1024
        self.default_width = 1024
        self.max_sequence_length = 4096
        self._drop_idx = None
        self._img_token_id = None

    def post_load_weights(self) -> None:
        # The 1.x hook registers an incompatible transformer and TeaCache extractor.
        BasePipeline.post_load_weights(self)

    def classify_request_failure(self, exc: BaseException) -> Optional[str]:
        if isinstance(exc, QwenImage21RequestError):
            return "client"
        return super().classify_request_failure(exc)

    @property
    def default_warmup_resolutions(self) -> List[Tuple[int, int]]:
        return [(1024, 1024)]

    @property
    def default_warmup_num_frames(self) -> List[int]:
        return [1]

    @property
    def resolution_multiple_of(self) -> Tuple[int, int]:
        return (self.vae_scale_factor * 2, self.vae_scale_factor * 2)

    @property
    def default_generation_params(self) -> dict:
        return dict(_QWEN_IMAGE_21_DEFAULT_GENERATION_PARAMS)

    @staticmethod
    def calculate_shift(*args: Any, **kwargs: Any) -> float:
        return calculate_shift(*args, **kwargs)

    @staticmethod
    def _pack_latents(
        latents: torch.Tensor,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        return pack_latents(latents, batch_size, num_channels_latents, height, width)

    @staticmethod
    def _unpack_latents(
        latents: torch.Tensor, height: int, width: int, vae_scale_factor: int
    ) -> torch.Tensor:
        return unpack_latents(latents, height, width, vae_scale_factor)

    def _init_transformer(self) -> None:
        logger.info("Creating Qwen-Image 2.1 transformer")
        model_config = self.pipeline_config.model_configs["transformer"]
        pretrained = getattr(model_config, "pretrained_config", None)

        def _cfg(name: str, default: Any) -> Any:
            if pretrained is None:
                return default
            if isinstance(pretrained, dict):
                return pretrained.get(name, default)
            return getattr(pretrained, name, default)

        self.transformer = QwenImage21Transformer2DModel(
            model_config=model_config,
            patch_size=_cfg("patch_size", 1),
            in_channels=_cfg("in_channels", 64),
            out_channels=_cfg("out_channels", 64),
            num_layers=_cfg("num_layers", 32),
            attention_head_dim=_cfg("attention_head_dim", 128),
            num_attention_heads=_cfg("num_attention_heads", 32),
            context_in_dim=_cfg("context_in_dim", 4096),
            mlp_ratio=_cfg("mlp_ratio", 3),
            axes_dims_rope=tuple(_cfg("axes_dims_rope", (16, 56, 56))),
            eps=_cfg("eps", 1e-6),
            causal_condition=_cfg("causal_condition", True),
        )

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
    ) -> None:
        model_index = Path(checkpoint_dir) / "model_index.json"
        if model_index.is_file():
            with model_index.open(encoding="utf-8") as f:
                if json.load(f).get("sample_sigmas") is not None:
                    raise ValueError(
                        "Qwen-Image 2.1 does not support checkpoints with sample_sigmas "
                        "(including Turbo)."
                    )

        skip_components = skip_components or []
        if PipelineComponent.PROCESSOR not in skip_components:
            from transformers import Qwen3VLProcessor

            logger.info("Loading Qwen3-VL processor for Qwen-Image 2.1...")
            self.processor = Qwen3VLProcessor.from_pretrained(checkpoint_dir, subfolder="processor")
            self.tokenizer = getattr(self.processor, "tokenizer", None)
            if self.tokenizer is None:
                raise ValueError("Qwen-Image 2.1 requires a Qwen3-VL processor with a tokenizer.")
            sys_message = [
                {"role": "system", "content": [{"type": "text", "text": self.sys_prompt}]}
            ]
            sys_tokens = self.processor.apply_chat_template(
                sys_message, tokenize=True, return_dict=False
            )
            self._drop_idx = len(sys_tokens[0])
            self._img_token_id = self.tokenizer.encode("<|image_pad|>")[0]

        if PipelineComponent.TEXT_ENCODER not in skip_components:
            from transformers import Qwen3VLForConditionalGeneration

            logger.info("Loading Qwen3-VL text encoder for Qwen-Image 2.1...")
            self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                checkpoint_dir,
                subfolder="text_encoder",
                torch_dtype=self.pipeline_config.torch_dtype,
            ).to(self.device)

        if PipelineComponent.VAE not in skip_components:
            vae_cls, vae_name = _resolve_qwen_image_21_vae_fallback()
            logger.info("Loading declared Diffusers %s image-VAE fallback...", vae_name)
            self.vae = vae_cls.from_pretrained(
                checkpoint_dir,
                subfolder="vae",
                torch_dtype=self.pipeline_config.torch_dtype,
            ).to(self.device)
            self.vae_scale_factor = int(getattr(self.vae.config, "scale_factor_spatial", 16))
            self.latent_channels = int(getattr(self.vae.config, "z_dim", 64))

        if PipelineComponent.SCHEDULER not in skip_components:
            logger.info("Loading Diffusers FlowMatch scheduler with Qwen-Image 2.1 defaults...")
            self.scheduler = self.scheduler_class.from_pretrained(
                checkpoint_dir, subfolder="scheduler"
            )

    def load_weights(self, weights: dict) -> None:
        if self.transformer is not None:
            transformer_weights = weights.get("transformer", weights)
            self.transformer.load_weights(transformer_weights)
            self.transformer.to_inference_dtype().eval()
        self._target_dtype = self.pipeline_config.torch_dtype

    def offload_pipeline_components(self) -> dict[str, torch.nn.Module]:
        components = super().offload_pipeline_components()
        if self.transformer is not None:
            components[PipelineComponent.TRANSFORMER.value] = self.transformer
        return components

    def default_offload_stages(self) -> tuple[OffloadPipelineStage, ...]:
        from tensorrt_llm._torch.visual_gen.offloading import OffloadPipelineStage

        return (
            OffloadPipelineStage((PipelineComponent.TEXT_ENCODER.value,)),
            OffloadPipelineStage((PipelineComponent.TRANSFORMER.value,)),
            OffloadPipelineStage((PipelineComponent.VAE.value,)),
        )

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        del num_frames
        with torch.no_grad():
            self.forward(
                prompt="warmup",
                height=height,
                width=width,
                num_inference_steps=max(steps, 2),
                seed=42,
                max_sequence_length=64,
            )

    def _qwen_image_21_runtime_config(self) -> dict[str, Any]:
        return {
            "model_name": "qwen-image-2.1",
            "pipeline_class_name": "QwenImage21Pipeline",
            "default_num_inference_steps": self.default_num_inference_steps,
            "vae_scale_factor": self.vae_scale_factor,
            "latent_channels": self.latent_channels,
            "uses_qwen3_vl_conditioning": True,
            "latent_packing": "unpatched_spatial_flatten",
            "target_mask_stride": 4,
            "scheduler": "QwenImage21FlowMatchEulerScheduler",
            "image_vae": "diffusers.AutoencoderKLQwenImage21 fallback",
        }

    def _get_qwen_prompt_embeds(
        self,
        prompt: list[str],
        device: torch.device,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        prompts = [self.prompt_template_t2i.format(text or " ") for text in prompt]
        model_inputs = self.processor(
            text=prompts, padding=True, padding_side="left", return_tensors="pt"
        )
        seq_len = model_inputs.input_ids.shape[1]
        if seq_len > self.tokenizer_max_length + self._drop_idx:
            raise QwenImage21RequestError("Prompt exceeds the Qwen-Image 2.1 text encoder limit.")

        # Left padding makes the retained tokens a suffix. Compute bounds and masks
        # before BatchFeature.to moves the processor tensors to the encoder device.
        lengths = model_inputs.attention_mask.sum(dim=1) - self._drop_idx
        if (lengths <= 0).any():
            raise QwenImage21RequestError("Prompt contains no tokens after the system prefix.")
        starts = (seq_len - lengths).tolist()
        slots = torch.nn.utils.rnn.pad_sequence(
            [
                ids[start:] == self._img_token_id
                for ids, start in zip(model_inputs.input_ids, starts)
            ],
            batch_first=True,
        )
        mask = None
        if min(starts) != max(starts):
            mask = (torch.arange(slots.size(1)) < lengths[:, None]).long().to(device)
        model_inputs = model_inputs.to(device)

        forward_kwargs = {
            "input_ids": model_inputs.input_ids,
            "attention_mask": model_inputs.attention_mask,
            "output_hidden_states": True,
        }
        if hasattr(model_inputs, "mm_token_type_ids"):
            forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

        text_model = getattr(self.text_encoder.model, "language_model", self.text_encoder.model)
        handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            outputs = self.text_encoder(**forward_kwargs)
        finally:
            handle.remove()
        hidden_states = outputs.hidden_states[-1]

        prompt_embeds = torch.nn.utils.rnn.pad_sequence(
            [row[start:] for row, start in zip(hidden_states, starts)], batch_first=True
        )
        return prompt_embeds, mask, slots.to(device)

    def _encode_prompt(
        self,
        prompt: List[str],
        device: torch.device,
        max_sequence_length: int,
        num_images_per_prompt: int = 1,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        embeds, mask, slots = self._get_qwen_prompt_embeds(prompt, device)

        def expand(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor[:, :max_sequence_length]
            if num_images_per_prompt == 1:
                return tensor
            return tensor.repeat_interleave(num_images_per_prompt, dim=0)

        return (
            expand(embeds).to(dtype=self.dtype, device=device),
            expand(mask) if mask is not None else None,
            expand(slots),
        )

    def _prepare_latents(
        self,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[torch.Generator],
        image_latents: Optional[torch.Tensor] = None,
        latents: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = 2 * (int(height) // (self.vae_scale_factor * 2))
        w = 2 * (int(width) // (self.vae_scale_factor * 2))
        if latents is None:
            shape = (batch_size, 1, num_channels_latents, h, w)
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            latents = self._pack_latents(latents, batch_size, num_channels_latents, h, w)
        else:
            latents = latents.to(device=device, dtype=dtype)
        return latents, image_latents

    def _decode_latents(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = latents.to(self.vae.dtype)
        z_dim = self.vae.config.z_dim
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            torch.tensor(self.vae.config.latents_std)
            .view(1, z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents * latents_std + latents_mean
        image = self.vae.decode(latents, return_dict=False)[0]
        image = image[:, :, 0]
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.permute(0, 2, 3, 1)
        image = (image * 255).round().to(torch.uint8)
        return image

    def infer(self, req: DiffusionRequest) -> PipelineOutput:
        params = req.params
        if params.image_reference:
            raise QwenImage21RequestError("Qwen-Image 2.1 does not support image_reference.")
        num_per = params.num_images_per_prompt or 1
        base_prompts = req.prompt if isinstance(req.prompt, list) else [req.prompt]
        prompts = [p for p in base_prompts for _ in range(num_per)]
        negative = params.negative_prompt
        if negative is not None:
            negative = self._normalize_negative_prompt(negative, len(base_prompts))
            negative = [n for n in negative for _ in range(num_per)]
        return self.forward(
            prompt=prompts,
            negative_prompt=negative,
            height=params.height,
            width=params.width,
            num_inference_steps=params.num_inference_steps,
            negative_prompt_cfg_scale=params.guidance_scale,
            seed=params.seed,
            max_sequence_length=params.max_sequence_length,
        )

    @torch.inference_mode()
    def forward(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        image: Any | None = None,
        height: int | None = 1024,
        width: int | None = 1024,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
        negative_prompt_cfg_scale: float = 1.0,
        seed: int = 42,
        max_sequence_length: int = 4096,
        sigmas: Optional[list] = None,
        use_kv_cache: bool = True,
        **kwargs: Any,
    ) -> PipelineOutput:
        """Qwen-Image 2.1 text-to-image forward path."""
        if image is not None or kwargs.get("image_reference") is not None:
            raise QwenImage21RequestError("Qwen-Image 2.1 does not support reference images.")

        pipeline_start = time.time()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        if isinstance(prompt, str):
            prompt = [prompt]
        batch_size = len(prompt)
        if not batch_size or any(not isinstance(text, str) for text in prompt):
            raise QwenImage21RequestError("prompt must contain at least one string.")
        negative_texts = (
            [negative_prompt] if isinstance(negative_prompt, str) else (negative_prompt or [])
        )
        if any(not isinstance(text, str) for text in negative_texts):
            raise QwenImage21RequestError("negative_prompt must contain strings.")
        # Check both branches on every rank before any CFG-specific execution.
        if any("<|image_pad|>" in text for text in [*prompt, *negative_texts]):
            raise QwenImage21RequestError(
                "Prompts must not contain the reserved <|image_pad|> token."
            )
        if (
            isinstance(max_sequence_length, bool)
            or not isinstance(max_sequence_length, int)
            or not 1 <= max_sequence_length <= 4096
        ):
            raise QwenImage21RequestError("max_sequence_length must be an integer from 1 to 4096.")
        cfg_scale = negative_prompt_cfg_scale
        use_cfg = cfg_scale > 1.0 and negative_prompt is not None
        if cfg_scale > 1.0 and negative_prompt is None:
            logger.warning("Qwen-Image 2.1 CFG requires a negative prompt; guidance is disabled.")
        elif cfg_scale <= 1.0 and negative_prompt is not None:
            logger.warning("Qwen-Image 2.1 ignores negative_prompt when CFG scale <= 1.")
        do_cfg_parallel, cfg_size, cfg_rank, cfg_pg = self._cfg_parallel_state(use_cfg)
        device = self.device
        generator = make_noise_generator(seed, device)

        if height is None or width is None:
            raise QwenImage21RequestError(
                "height and width must be set for text-to-image requests."
            )
        multiple_of = self.vae_scale_factor * 2
        for name, value in (("height", height), ("width", width)):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not multiple_of <= value <= 4096
                or value % multiple_of
            ):
                raise QwenImage21RequestError(
                    f"{name} must be a multiple of {multiple_of} between {multiple_of} and 4096."
                )

        logger.info("Encoding Qwen-Image 2.1 prompt...")
        prompt_embeds, prompt_embeds_mask, image_pad_mask = self._encode_prompt(
            prompt, device, max_sequence_length
        )
        num_channels_latents = int(
            getattr(self.transformer.config, "in_channels", self.latent_channels)
        )
        latents, _ = self._prepare_latents(
            batch_size,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
        )
        img_shapes = [
            [(1, height // self.vae_scale_factor, width // self.vae_scale_factor)]
        ] * batch_size
        img_mask = append_target_slots(image_pad_mask.bool(), latents.shape[1])
        neg_embeds = neg_embeds_mask = neg_img_mask = None
        if use_cfg:
            negative_prompt = self._normalize_negative_prompt(negative_prompt, batch_size)
            neg_embeds, neg_embeds_mask, neg_image_pad_mask = self._encode_prompt(
                negative_prompt, device, max_sequence_length
            )
            neg_img_mask = append_target_slots(neg_image_pad_mask.bool(), latents.shape[1])

        sigmas_np = (
            sigmas
            if sigmas is not None
            else np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        )
        mu = calculate_shift(
            latents.shape[1],
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 8192),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 0.9),
        )
        self.scheduler.set_timesteps(sigmas=sigmas_np, device=device, mu=mu)
        timesteps = self.scheduler.timesteps
        self.scheduler.set_begin_index(0)

        timer.mark_denoise_start()
        kv_cache = None
        neg_kv_cache = None
        cache_enabled = (
            bool(use_kv_cache)
            and hasattr(self.transformer, "transformer_blocks")
            and getattr(self.transformer.config, "causal_condition", True)
        )
        if cache_enabled:
            kv_cache = QwenImage21KVCache(len(self.transformer.transformer_blocks))
            if use_cfg:
                neg_kv_cache = QwenImage21KVCache(len(self.transformer.transformer_blocks))
        logger.info(
            "Denoising Qwen-Image 2.1 (%d steps, kv_cache=%s)...", len(timesteps), cache_enabled
        )
        for i, t in self._profile_denoise_steps(timesteps):
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            kv_cache_mode = (
                "extract" if cache_enabled and i == 0 else ("cached" if cache_enabled else None)
            )

            def predict(negative: bool) -> torch.Tensor:
                with self.transformer.cache_context("uncond" if negative else "cond"):
                    prediction = self.transformer(
                        hidden_states=latents,
                        timestep=timestep / 1000,
                        encoder_hidden_states=neg_embeds if negative else prompt_embeds,
                        encoder_hidden_states_mask=neg_embeds_mask
                        if negative
                        else prompt_embeds_mask,
                        img_shapes=img_shapes,
                        img_mask=neg_img_mask if negative else img_mask,
                        kv_cache=neg_kv_cache if negative else kv_cache,
                        kv_cache_mode=kv_cache_mode,
                        return_dict=False,
                    )[0]
                return prediction[:, -latents.size(1) :]

            neg_noise_pred = None
            if do_cfg_parallel:
                local_prediction = predict(cfg_rank != 0).contiguous()
                predictions = [torch.empty_like(local_prediction) for _ in range(cfg_size)]
                dist.all_gather(predictions, local_prediction, group=cfg_pg)
                noise_pred, neg_noise_pred = predictions
            else:
                noise_pred = predict(False)
                if use_cfg:
                    neg_noise_pred = predict(True)
            if neg_noise_pred is not None:
                # Unlike Qwen-Image 1.x, Diffusers 2.1 does not renormalize CFG predictions.
                noise_pred = neg_noise_pred + cfg_scale * (noise_pred - neg_noise_pred)
            latents_dtype = latents.dtype
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if latents.dtype != latents_dtype:
                latents = latents.to(latents_dtype)

        timer.mark_post_start()
        logger.info("Decoding Qwen-Image 2.1 latents...")
        image = self.decode_latents(
            latents, lambda value: self._decode_latents(value, height, width)
        )
        logger.info("Qwen-Image 2.1 pipeline total: %.2fs", time.time() - pipeline_start)
        timer.mark_end()
        return timer.fill(PipelineOutput(image=image))


__all__ = ["QwenImage21Pipeline"]
