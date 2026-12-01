# SPDX-FileCopyrightText: Copyright (c) 2026 Black Forest Labs, Inc.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX.3-klein ``variants/nvfp4`` on one SM120 GPU: text-to-image and reference-image edits.

Not registered in the pipeline registry: ``models/flux3/routing.py`` returns this class for
``Flux3DistilledModularPipeline`` when ``TLLM_VISUALGEN_MODELING2_FLUX3`` opts in and the
deployment fits (see the router for the claim).

The request contract and the conditioning are V1's (``models/flux3/pipeline_flux3.py``), read
through its helpers rather than copied: reference decoding and preprocessing (up to
``MAX_REFERENCES``; one reference fitted to a canvas of at most 4 MP and reflect-padded, with the
output cropped back; several fitted under 1 MP and center-cropped), the noise draw, position
ids, the packed layout, the scheduler (constant shift, linear sigmas 1 .. 1/N), the latent
patchify / normalization and the VAE decode arithmetic. What this target changes is the
denoiser (``transformer.py``: NVFP4 / FP8 kernels, step batching, per-layout CUDA graphs and a
side stream for gate_up), the text encoder's execution (``text_encoder.py``) and the VAE mode.
"""

from __future__ import annotations

import dataclasses
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import PIL.Image
import torch
from diffusers.utils.torch_utils import randn_tensor
from torch import Tensor, nn

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig

# V1 imports (each listed in the FLUX.3 V1 dependency test): the request contract, the
# conditioning and the latent layout of the built-in FLUX.3 pipeline.
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import (
    DEFAULT_VAE_MODE,
    Flux3VAE,
    build_flux3_vae,
)
from tensorrt_llm._torch.visual_gen.models.flux3.packed import pack
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    DEFAULT_SIZE,
    MAX_REFERENCES,
    PATCH_SIZE,
    Flux3References,
    ReferenceInput,
    _patchify_latents,
    _prepare_image_ids,
    _prepare_text_ids,
    _unpatchify_latents,
    flux3_scheduler,
    load_reference_images,
    preprocess_references,
    set_flux3_timesteps,
)
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._torch.visual_gen.utils import classify_worker_error, make_noise_generator
from tensorrt_llm.logger import logger

from . import weights as _weights
from .text_encoder import Flux3KleinTextEncoder
from .transformer import (
    _TIME_DIM,
    GRAPH_REUSABLE_INPUTS,
    Flux3KleinTransformer,
    _NVFP4Block,
    _timestep_embedding,
)

_SM = (12, 0)
_IMAGE, _IMAGE_COND, _TEXT = "image", "image_cond", "text"
#: Rows every FP8 attention launch needs a multiple of (the kernel's 16-row Q/K tiles).
_ATTENTION_ROWS_MULTIPLE = 16
#: Default steps of the step-distilled klein flow map.
_DEFAULT_STEPS = 16
#: The FLUX 3 VAE mode (fast_vae) this target runs unless pipeline_config.vae_mode says otherwise.
_VAE_MODE = "fp8"
#: The pre-quantized transformer this target loads.
_VARIANT_DIR = os.path.join("variants", "nvfp4")


def _dit_config(diffusers_config: Any) -> SimpleNamespace:
    """The DiT hyperparameters `Flux3KleinTransformer` takes, from the diffusers
    ``transformer/config.json`` (routing checked them against ``variants/nvfp4/config.json``)."""
    c = diffusers_config
    heads, head_dim = c.num_attention_heads, c.attention_head_dim
    return SimpleNamespace(
        hidden_size=heads * head_dim,
        num_heads=heads,
        depth=c.num_layers,
        depth_single_blocks=c.num_single_layers,
        mlp_ratio=c.mlp_ratio,
        eps=getattr(c, "eps", 1e-6),
        axes_dim=tuple(c.axes_dims_rope),
        theta=c.rope_theta,
        context_in_dim=c.joint_attention_dim,
        in_channels={_IMAGE: c.in_channels, _IMAGE_COND: c.cond_in_channels},
    )


class Flux3KleinNvfp4Sm120Tp1Pipeline(BasePipeline):
    """FLUX.3-klein NVFP4 on one SM120 GPU: flow map, one prompt per request, no CFG."""

    supports_image_edit = True
    derive_output_size_from_reference = True

    def __init__(self, pipeline_config):
        capability = torch.cuda.get_device_capability()
        if capability != _SM:
            raise RuntimeError(
                f"the FLUX.3-klein NVFP4 V2 target runs on sm_{_SM[0]}{_SM[1]}, this device is "
                f"sm_{capability[0]}{capability[1]}"
            )
        super().__init__(pipeline_config)
        self._warmup_reference_keys: Set[tuple] = set()

    # -------------------------------------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------------------------------------

    def _init_transformer(self) -> None:
        self.transformer = Flux3KleinTransformer(_dit_config(self.config))

    def _setup_cuda_graphs(self) -> None:
        if not self.pipeline_config.cuda_graph.enable:
            return
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        # One graph per packed layout (t2i or i2i, token counts) besides the tensor shapes.
        runner.register_extra_key_fn("flux3_layout", lambda *args, **kwargs: kwargs.get("layout"))
        runner.register_reusable_inputs(GRAPH_REUSABLE_INPUTS)
        logger.info("CUDA graph runner: wrapping transformer.forward (with torch.compile)")
        self.transformer.forward = runner.wrap(self.transformer.forward)
        self._cuda_graph_runners["transformer"] = runner

    def load_transformer_weights(self, checkpoint_dir: str) -> Dict[str, Tensor]:
        """``variants/nvfp4/model.safetensors`` with its BFL tensor names (on the host)."""
        from safetensors.torch import load_file

        return load_file(os.path.join(checkpoint_dir, _VARIANT_DIR, "model.safetensors"))

    def load_weights(self, weights: Dict[str, Any]) -> None:
        logger.info("Loading FLUX.3-klein NVFP4 transformer weights...")
        _weights.load(self.transformer, weights.get(PipelineComponent.TRANSFORMER.value, weights))
        self.transformer.eval()

    def post_load_weights(self) -> None:
        # The tail kernel's workspace is zeroed once here, outside any graph capture, and
        # shared by every NVFP4 block.
        from ..ops.gemm.pair_residual import allocate_workspace

        workspace = allocate_workspace(self.device)
        for block in self.transformer.modules():
            if isinstance(block, _NVFP4Block):
                block.pair_workspace = workspace

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
        **kwargs,
    ) -> None:
        """The Qwen3-VL text encoder (diffusers ``text_encoder/``), the VAE and the scheduler."""
        skip_components = skip_components or []
        if PipelineComponent.TEXT_ENCODER not in skip_components:
            logger.info("Loading FLUX.3 text encoder...")
            self.text_encoder = (
                Flux3KleinTextEncoder(
                    os.path.join(checkpoint_dir, PipelineComponent.TEXT_ENCODER.value),
                    dtype=torch.bfloat16,
                )
                .to(device)
                .eval()
            )
        if PipelineComponent.VAE not in skip_components:
            logger.info("Loading FLUX.3 VAE...")
            self.vae = self._load_vae(checkpoint_dir, device)
        if PipelineComponent.SCHEDULER not in skip_components:
            self.scheduler = flux3_scheduler()

    def _load_vae(self, checkpoint_dir: str, device: torch.device) -> Flux3VAE:
        """The diffusers ``vae/`` (FP32) behind the FLUX 3 VAE modes, in ``fp8`` mode by default:
        the exact (FP32, compiled) encoder and a BF16-trunk decoder with E4M3 ResnetBlock convs
        (SM120; other output sizes fall back to the exact decoder). A ``pipeline_config.vae_mode``
        other than V1's default (``fp32``) selects that mode instead."""
        from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

        diffusers_vae = (
            AutoencoderKLFlux2.from_pretrained(
                os.path.join(checkpoint_dir, PipelineComponent.VAE.value),
                torch_dtype=torch.float32,
            )
            .to(device)
            .eval()
        )
        configured = self.pipeline_config.extra_attrs.get("vae_mode")
        mode = _VAE_MODE if configured in (None, DEFAULT_VAE_MODE) else configured
        logger.info(f"FLUX.3 VAE mode: {mode}")
        return build_flux3_vae(diffusers_vae, mode, device)

    def offload_pipeline_components(self) -> Dict[str, nn.Module]:
        return {}  # routing declines CPU offload

    def torch_compile(self) -> None:
        """Per-block compile (and the final layer), keeping the BF16 intermediate rounding."""
        transformer = self.transformer
        options = {"emulate_precision_casts": True}
        for name in ("image_blocks", "cond_blocks", "text_blocks", "single_blocks"):
            blocks = getattr(transformer, name)
            logger.info(f"torch.compile: transformer.{name} ({len(blocks)} blocks)")
            for i in range(len(blocks)):
                blocks[i] = torch.compile(blocks[i], dynamic=None, fullgraph=False, options=options)
        logger.info("torch.compile: transformer.final_layer")
        transformer.final_layer = torch.compile(
            transformer.final_layer, dynamic=None, fullgraph=False, options=options
        )

    # -------------------------------------------------------------------------------------------
    # Request contract (V1's)
    # -------------------------------------------------------------------------------------------

    @property
    def default_generation_params(self) -> dict:
        return {
            "height": DEFAULT_SIZE,
            "width": DEFAULT_SIZE,
            "num_inference_steps": _DEFAULT_STEPS,
        }

    @property
    def ref_slot_specs(self) -> Dict[str, RefSlotSpec]:
        return {
            "image_reference": RefSlotSpec(
                modality="image",
                roles=[RoleSpec(role="reference", min=0, max=MAX_REFERENCES)],
            )
        }

    @property
    def default_warmup_resolutions(self) -> List[Tuple[int, int]]:
        return [(DEFAULT_SIZE, DEFAULT_SIZE)]

    @property
    def default_warmup_num_frames(self) -> List[int]:
        return [1]

    @property
    def resolution_multiple_of(self) -> Tuple[int, int]:
        return (PATCH_SIZE, PATCH_SIZE)

    def validate_resolution(self, height: int, width: int, num_frames: int = 1) -> None:
        super().validate_resolution(height, width, num_frames)
        self._check_attention_rows("output image", (height // PATCH_SIZE) * (width // PATCH_SIZE))

    @staticmethod
    def _check_attention_rows(what: str, tokens: int) -> None:
        """The FP8 attention runs on 16-row tiles: every attention sequence (the image, the
        references together, and the joint image + references + text) needs a multiple of 16
        rows. Text windows are multiples of 80, so the image and reference counts decide."""
        if tokens % _ATTENTION_ROWS_MULTIPLE:
            raise ValueError(
                f"The FLUX.3-klein NVFP4 V2 target needs the {what} to cover a multiple of "
                f"{_ATTENTION_ROWS_MULTIPLE} tokens of {PATCH_SIZE} x {PATCH_SIZE} pixels, got "
                f"{tokens}. Choose sizes whose token counts are multiples of "
                f"{_ATTENTION_ROWS_MULTIPLE} (for example 1024x1024 or 2048x2048), or unset "
                "TLLM_VISUALGEN_MODELING2_FLUX3 to use the V1 pipeline."
            )

    def warmup_cache_key(self, height: int, width: int, num_frames: int = 1) -> tuple:
        return (height, width)

    @staticmethod
    def _reference_cache_key(height: int, width: int, references: Flux3References) -> tuple:
        return (height, width, len(references.images), references.shapes)

    def request_warmup_cache_key(self, req: Any) -> tuple:
        references = req.prepared_inputs.get("references")
        if references is None:
            return super().request_warmup_cache_key(req)
        return self._reference_cache_key(req.params.height, req.params.width, references)

    def classify_request_failure(self, exc: BaseException) -> Optional[str]:
        return classify_worker_error(exc)

    @staticmethod
    def _check_num_images(num_images_per_prompt: int) -> None:
        if num_images_per_prompt != 1:
            raise ValueError(
                "FLUX 3 generates one image per request; num_images_per_prompt must be 1, "
                f"got {num_images_per_prompt}."
            )

    def prepare_request(self, req: Any) -> None:
        """Reject unsupported image counts, then preprocess references and resolve the size."""
        params = req.params
        self._check_num_images(params.num_images_per_prompt)
        if not params.image_reference:
            return
        references, params.height, params.width = self._prepare_references(
            [ref.content for ref in params.image_reference], params.height, params.width
        )
        req.prepared_inputs["references"] = references

    def infer(self, req: Any) -> PipelineOutput:
        params = req.params
        self._check_num_images(params.num_images_per_prompt)
        prompts = [req.prompt] if isinstance(req.prompt, str) else list(req.prompt)
        if len(prompts) != 1:
            raise ValueError(f"FLUX 3 generates from one prompt per request, got {len(prompts)}.")
        if params.guidance_scale not in (None, 1.0):
            raise ValueError(
                "FLUX 3 Klein samples without classifier-free guidance; omit guidance_scale."
            )
        if params.negative_prompt:
            raise ValueError(
                "FLUX 3 Klein samples without classifier-free guidance and takes no negative prompt."
            )
        image = req.prepared_inputs.get("references")
        if image is None and params.image_reference:
            image = [ref.content for ref in params.image_reference]
        return self.forward(
            prompts[0],
            height=params.height,
            width=params.width,
            num_inference_steps=params.num_inference_steps,
            seed=params.seed,
            image=image,
        )

    def _prepare_references(
        self,
        image: Union[None, Flux3References, ReferenceInput, Sequence[ReferenceInput]],
        height: Optional[int],
        width: Optional[int],
    ) -> Tuple[Optional[Flux3References], int, int]:
        """V1's: references and output size; an omitted side takes the first reference's, else
        1024; a given side drops a single padded reference's crop-back."""
        if image is None:
            return None, height or DEFAULT_SIZE, width or DEFAULT_SIZE
        if isinstance(image, Flux3References):
            references = image
        else:
            references = preprocess_references(load_reference_images(image))
            if height is not None or width is not None:
                references = dataclasses.replace(references, crop=None)
        reference_height, reference_width = references.shapes[0]
        return references, height or reference_height, width or reference_width

    # -------------------------------------------------------------------------------------------
    # Warmup
    # -------------------------------------------------------------------------------------------

    def warmup(self) -> None:
        self._warmup_reference_keys = set()
        super().warmup()
        self._warmed_up_shapes |= self._warmup_reference_keys

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """Text-to-image and a same-size single-reference edit, each at the first text window;
        then text-to-image at the default step count, whose step-batched text stream is its own
        compiled shape."""
        if self.text_encoder is not None:
            self.text_encoder.warmup()
        reference = PIL.Image.new("RGB", (width, height), (128, 128, 128))
        references, _, _ = self._prepare_references([reference], height, width)
        self._warmup_reference_keys.add(self._reference_cache_key(height, width, references))
        prompt = "warmup"
        for image in (None, references):
            self.forward(
                prompt, height=height, width=width, num_inference_steps=steps, seed=42, image=image
            )
        if steps != _DEFAULT_STEPS:
            self.forward(
                prompt, height=height, width=width, num_inference_steps=_DEFAULT_STEPS, seed=42
            )

    # -------------------------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def forward(
        self,
        prompt: str,
        *,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        seed: int,
        image: Union[None, Flux3References, ReferenceInput, Sequence[ReferenceInput]] = None,
    ) -> PipelineOutput:
        """Generate one image; with up to 10 reference ``image`` inputs, an image-to-image edit.

        Returns a PipelineOutput whose image is uint8 [1, H, W, 3] on the decoding rank.
        """
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        start = time.time()
        if not isinstance(prompt, str):
            raise ValueError("FLUX 3 takes one prompt string per request.")
        steps = _DEFAULT_STEPS if num_inference_steps is None else num_inference_steps
        if steps < 1:
            raise ValueError(f"num_inference_steps must be positive, got {steps}.")

        references, height, width = self._prepare_references(image, height, width)
        self.validate_resolution(height, width, 1)
        if references is not None:
            self._check_attention_rows("references", references.num_tokens)

        input_ids, attention_mask = self.text_encoder.tokenize(prompt)
        context = self.text_encoder.encode(input_ids, attention_mask)
        if self.vae is not None:
            # As V1: the VAE modes build each output and reference size on first use (warmup
            # covers the warmup shapes); an unbuilt shape would run the eager FP32 VAE.
            self.vae.warmup([(height, width)], encode=False)
            if references is not None:
                self.vae.warmup([tuple(r.shape[-2:]) for r in references.images], decode=False)
        conditioning = self._encode_references(references) if references is not None else None
        latents, latent_ids = self._prepare_latents(height, width, seed)

        timer.mark_denoise_start()
        latents = self._denoise(latents, latent_ids, context, conditioning, steps)
        timer.mark_post_start()
        crop = references.crop if references is not None else None
        output = self.decode_latents(latents, lambda x: self._decode(x, height, width, crop))
        timer.mark_end()
        if self.rank == 0:
            logger.info(
                f"FLUX 3 (V2) generated {height}x{width} with {steps} steps and "
                f"{len(references.images) if references is not None else 0} reference(s) "
                f"in {time.time() - start:.2f}s"
            )
        return timer.fill(PipelineOutput(image=output))

    def _prepare_latents(self, height: int, width: int, seed: int) -> Tuple[Tensor, Tensor]:
        """V1's noise: tokens [H/16 * W/16, C] bf16 from Diffusers' FP32 draw, and their ids."""
        latent_height, latent_width = height // PATCH_SIZE, width // PATCH_SIZE
        channels = self.transformer.in_channels[_IMAGE]
        noise = randn_tensor(
            (1, channels, latent_height, latent_width),
            generator=make_noise_generator(seed, self.device),
            device=self.device,
            dtype=torch.float32,
        )
        latents = noise.to(torch.bfloat16).flatten(2).transpose(1, 2)[0].contiguous()
        return latents, _prepare_image_ids(latent_height, latent_width, self.device)

    def _encode_references(self, references: Flux3References) -> Tuple[Tensor, Tensor]:
        """V1's: normalized packed reference tokens [N, C] bf16 and ids; reference i at l = -1 - i."""
        vae = self.vae
        mean, std = vae.bn_mean_std(self.device, vae.dtype)
        tokens, ids = [], []
        for index, image in enumerate(references.images):
            latents = vae.encode(image.to(self.device, vae.dtype))
            latents = (_patchify_latents(latents) - mean) / std
            latent_height, latent_width = latents.shape[-2:]
            tokens.append(latents.flatten(2).transpose(1, 2)[0])
            ids.append(
                _prepare_image_ids(latent_height, latent_width, self.device, l_coord=-(1 + index))
            )
        return torch.cat(tokens).to(torch.bfloat16), torch.cat(ids)

    def _decode(
        self, latents: Tensor, height: int, width: int, crop: Optional[Tuple[int, int, int, int]]
    ) -> Tensor:
        """V1's: image tokens to uint8 [1, H, W, 3], cropped back to a single padded reference."""
        vae = self.vae
        latents = latents.reshape(1, height // PATCH_SIZE, width // PATCH_SIZE, -1)
        latents = latents.permute(0, 3, 1, 2)
        mean, std = vae.bn_mean_std(latents.device, latents.dtype)
        latents = _unpatchify_latents(latents * std + mean)
        image = vae.decode(latents.to(vae.dtype))
        if crop is not None:
            left, top, right, bottom = crop
            image = image[..., top:bottom, left:right]
        image = (image * 0.5 + 0.5).clamp(0, 1)
        return (image.permute(0, 2, 3, 1) * 255).round().to(torch.uint8)

    def _denoise(
        self,
        latents: Tensor,
        latent_ids: Tensor,
        context: Tensor,
        conditioning: Optional[Tuple[Tensor, Tensor]],
        num_inference_steps: int,
    ) -> Tensor:
        """Flow-map Euler steps over the image tokens, with V1's schedule and step.

        Once per request: the RoPE tables and row pickers, each step's target-time row, the text
        stream for every step (M = N * T) and the image stream's vec rows (M = N). Per step: the
        transformer forward (a CUDA graph per layout) and the scheduler step.
        """
        transformer = self.transformer
        device = latents.device
        sample = {
            _IMAGE: (latents, latent_ids),
            _TEXT: (context, _prepare_text_ids(context.shape[0], device)),
        }
        if conditioning is not None:
            sample[_IMAGE_COND] = conditioning
        channels = {_TEXT: transformer.context_in_dim, **transformer.in_channels}
        inputs = pack([sample], channels).kwargs()
        layout = inputs["layout"]
        prepared = transformer.prepare_request(inputs, layout)

        timesteps = set_flux3_timesteps(self.scheduler, num_inference_steps, device)
        # The image flow time and, flow map, each step's target time (the next timestep, the last
        # one zero), both rounded to the activation dtype as V1's transformer rounds them.
        image_times = (timesteps / 1000).to(torch.bfloat16)
        targets = (torch.cat([timesteps[1:], timesteps.new_zeros(1)]) / 1000).to(torch.bfloat16)
        ref = transformer.ref_rows(targets)
        zero_time = torch.zeros(1, device=device, dtype=torch.bfloat16)  # text and references
        text_steps = transformer.prepare_text_steps(
            inputs[f"x_{_TEXT}"], zero_time, ref, prepared.pop("text_cos"), prepared.pop("text_sin")
        )
        image_steps = transformer.prepare_image_steps(image_times, ref, torch.bfloat16)
        step_kwargs: Dict[str, Tensor] = {}
        if conditioning is not None:
            step_kwargs["x_image_cond"] = inputs[f"x_{_IMAGE_COND}"]
            step_kwargs["_flux3_image_cond_vec"] = transformer.time_in(
                _timestep_embedding(zero_time, _TIME_DIM, torch.bfloat16)
            ).unsqueeze(0)

        length = context.shape[0]
        tokens = text_steps["tokens"]
        single_shift, single_scale, single_gate = text_steps["single"]
        for step, timestep in self._profile_denoise_steps(timesteps):
            if conditioning is not None:
                step_kwargs["timesteps_ref"] = targets[step : step + 1]
            velocity = transformer(
                layout=layout,
                x_image=latents,
                _flux3_image_step_early=image_steps["early"][step],
                _flux3_image_step_single=image_steps["single"][step],
                _flux3_image_step_final=image_steps["final"][step],
                _flux3_text_step_tokens=tokens[:, step * length : (step + 1) * length],
                _flux3_text_step_single_shift=single_shift[:, step : step + 1],
                _flux3_text_step_single_scale=single_scale[:, step : step + 1],
                _flux3_text_step_single_gate=single_gate[:, step : step + 1],
                **prepared,
                **step_kwargs,
            )
            latents = self.scheduler.step(velocity, timestep, latents, return_dict=False)[0]
        return latents
