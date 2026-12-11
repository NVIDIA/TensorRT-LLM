# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX.3-klein ``variants/nvfp4`` on one SM107 GPU: text-to-image and reference-image edits.

Not registered in the pipeline registry: ``models/flux3/routing.py`` returns this class for
``Flux3DistilledModularPipeline`` when ``TLLM_VISUALGEN_MODELING2_FLUX3`` opts in and the
deployment fits (see the router for the claim).

This target runs what the built-in pipeline (``Flux3DistilledPipeline``) runs for the same
deployment on an SM107 GPU: VANILLA attention, one GPU, one prompt per request, no
classifier-free guidance. The request contract, the text conditioning (``text_encoder.py``),
reference decoding, preprocessing and encoding, the noise draw, the position ids and packed
layout, the scheduler, the per-step transformer call, the Prims-TS tactic contexts around warmup
and denoising, the VAE (``pipeline_config.vae_mode``, V1's default ``fp32``) and the decode are
V1's, through V1's helpers where it exposes them. The denoiser is ``transformer.py``; it is
compiled block by block and CUDA-graphed (when enabled) by ``BasePipeline``, as V1's is.

``levers.py`` names the levers and the ones on by default (``levers.DEFAULT``:
``text_rms_norm``), read from ``TLLM_FLUX3_SM107_LEVERS`` once when the pipeline is built
(``self.levers``, logged with their source; ``none`` turns every lever off) and passed to the
transformer and the text encoder. Here: ``edit_cuda_graph`` (edits run under the transformer
CUDA graph of their packed layout instead of bypassing it) and ``graph_copy_skip`` (a graph
replay skips the copies of ``_denoise``'s step-invariant kwargs after a request's first step),
both opt-in. With ``text_rms_norm``, warmup also captures the text encoder as one CUDA graph
per warmup text window, whatever ``cuda_graph_config.enable`` says (as the sm_120 target
does), which ``_encode_prompt`` replays (``text_encoder.TextEncoderGraphs``, bitwise the
eager encoder).

**Klein Base mode** (``Flux3KleinBaseNvfp4Sm107Tp1Pipeline``): ``routing.route_base`` returns
it for ``Flux3ModularPipeline`` (``flux-3-image-klein-base``: the same DiT and
``variants/nvfp4`` precision layout, without the flow map) under the same opt-in. It runs what
V1's ``Flux3Pipeline`` runs for that deployment: 50 steps and classifier-free guidance 3.5 by
default, the prompt and the negative prompt (empty when omitted) encoded one after the other
and packed as two samples (one at guidance 1), the text and reference streams computed once per
request (``transformer.Flux3KleinBaseTransformer.prepare_static_inputs``), V1's Euler steps on
the guided velocity ``uncond + scale * (cond - uncond)``. Everything else is this module's
distilled pipeline. It logs ``BASE_MODE_LOG`` once when it is built; the distilled pipeline
never does.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import PIL.Image
import torch
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.utils.torch_utils import randn_tensor
from torch import Tensor

from tensorrt_llm._torch.autotuner import AutoTuner

# V1 imports (each listed in the FLUX.3 V1 dependency test): the request contract, the
# conditioning, the latent layout and the Prims-TS tactic contexts of the built-in FLUX.3
# pipeline.
from tensorrt_llm._torch.visual_gen import prims_ts
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import (
    DEFAULT_VAE_MODE,
    Flux3VAE,
    build_flux3_vae,
    check_vae_mode,
)
from tensorrt_llm._torch.visual_gen.models.flux3.packed import pack
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    DEFAULT_SIZE,
    MAX_REFERENCES,
    PATCH_SIZE,
    WARMUP_TEXT_WINDOWS,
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
from tensorrt_llm._torch.visual_gen.models.flux3.transformer_flux3 import Flux3TransformerConfig
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._torch.visual_gen.utils import classify_worker_error, make_noise_generator
from tensorrt_llm.logger import logger

from . import levers as _levers
from . import text_encoder as _text_encoder
from . import weights as _weights
from .transformer import (
    IMAGE,
    IMAGE_COND,
    ROPE_TABLE_KEY,
    STATIC_STREAM_FIELDS,
    TEXT,
    Flux3KleinBaseTransformer,
    Flux3KleinTransformer,
)

_SM = (10, 7)
#: Default steps of the step-distilled klein flow map.
_DEFAULT_STEPS = 16
#: The pre-quantized transformer this target loads.
_VARIANT_DIR = os.path.join("variants", "nvfp4")
#: transformer.forward kwargs of ``_denoise`` that are the same tensors at every step of a request
#: (built once per request, never written in place: the RoPE cos/sin and the prebuilt RoPE tables
#: of ``prepare_static_inputs``, the conditioning tokens);
#: ``graph_copy_skip`` lets a graph replay skip their copy after the first step.
_GRAPH_REUSABLE_INPUTS = frozenset(
    {
        f"_flux3_{stream}_{table}"
        for stream in (IMAGE, IMAGE_COND, TEXT, "joint")
        for table in ("cos", "sin", ROPE_TABLE_KEY)
    }
    | {f"x_{TEXT}", f"x_{IMAGE_COND}"}
)

#: Klein Base mode: V1 ``Flux3Pipeline``'s default steps and classifier-free guidance scale.
_BASE_DEFAULT_STEPS = 50
_BASE_DEFAULT_GUIDANCE = 3.5
#: Logged once when a Klein Base mode pipeline is built (``Flux3KleinBaseNvfp4Sm107Tp1Pipeline``);
#: the distilled pipeline and V1 never log it.
BASE_MODE_LOG = "FLUX.3 sm_107 target: Klein Base mode"
#: Klein Base mode's step-invariant transformer kwargs: the distilled ones, and the text and
#: reference streams ``prepare_static_inputs`` computes once per request.
_BASE_GRAPH_REUSABLE_INPUTS = _GRAPH_REUSABLE_INPUTS | frozenset(
    f"_flux3_{stream}_{field}" for stream in (IMAGE_COND, TEXT) for field in STATIC_STREAM_FIELDS
)


def _dit_config(pretrained_config: Any) -> SimpleNamespace:
    """The DiT hyperparameters ``Flux3KleinTransformer`` takes, read from the diffusers
    ``transformer/config.json`` as V1 reads it (``Flux3TransformerConfig``: unknown or missing
    keys raise)."""
    arch = Flux3TransformerConfig.from_pretrained_config(pretrained_config)
    return SimpleNamespace(
        hidden_size=arch.hidden_size,
        num_heads=arch.num_attention_heads,
        depth=arch.num_layers,
        depth_single_blocks=arch.num_single_layers,
        mlp_ratio=arch.mlp_ratio,
        eps=arch.eps,
        axes_dim=tuple(arch.axes_dims_rope),
        theta=arch.rope_theta,
        timestep_channels=arch.timestep_channels,
        context_in_dim=arch.joint_attention_dim,
        in_channels={IMAGE: arch.in_channels, IMAGE_COND: arch.cond_in_channels},
    )


class Flux3KleinNvfp4Sm107Tp1Pipeline(BasePipeline):
    """FLUX.3-klein NVFP4 on one SM107 GPU: flow map, one prompt per request, no CFG."""

    supports_image_edit = True
    derive_output_size_from_reference = True

    def __init__(self, pipeline_config):
        capability = torch.cuda.get_device_capability()
        if capability != _SM:
            raise RuntimeError(
                f"the FLUX.3-klein NVFP4 V2 target runs on sm_{_SM[0]}{_SM[1]}, this device is "
                f"sm_{capability[0]}{capability[1]}"
            )
        # Read before BasePipeline.__init__, which builds the transformer and its graph runner.
        # The default drops text_rms_norm unless the text encoder loads in bf16 (self.dtype).
        levers, source = _levers.from_env(bf16=pipeline_config.torch_dtype == torch.bfloat16)
        self.levers: frozenset[str] = levers
        logger.info(
            f"FLUX.3 sm_107 target levers: {', '.join(sorted(levers)) or 'none'} ({source})"
        )
        super().__init__(pipeline_config)
        self.processor: Optional[Any] = None
        # The text encoder's CUDA graphs (built with the encoder under text_rms_norm, captured
        # by warmup); None runs the eager encoder.
        self._text_graphs: Optional[_text_encoder.TextEncoderGraphs] = None
        self._warmup_reference_keys: Set[tuple] = set()
        # The VAE behind pipeline_config.vae_mode; self.vae stays the Diffusers module.
        self.vae_mode: str = pipeline_config.extra_attrs.get("vae_mode", DEFAULT_VAE_MODE)
        self.fast_vae: Optional[Flux3VAE] = None
        # Fail before any weights load when the mode cannot run on this GPU.
        check_vae_mode(self.vae_mode, self.device)

    # -------------------------------------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------------------------------------

    def _init_transformer(self) -> None:
        self.transformer = Flux3KleinTransformer(_dit_config(self.config), self.levers)

    def _setup_cuda_graphs(self) -> None:
        super()._setup_cuda_graphs()
        runner = self._cuda_graph_runners.get(PipelineComponent.TRANSFORMER.value)
        if runner is not None and "graph_copy_skip" in self.levers:
            runner.register_reusable_inputs(_GRAPH_REUSABLE_INPUTS)

    def load_transformer_weights(self, checkpoint_dir: str) -> Dict[str, Tensor]:
        """``variants/nvfp4/model.safetensors`` with its BFL tensor names (on the host)."""
        from safetensors.torch import load_file

        return load_file(os.path.join(checkpoint_dir, _VARIANT_DIR, "model.safetensors"))

    def load_weights(self, weights: Dict[str, Any]) -> None:
        logger.info("Loading FLUX.3-klein NVFP4 transformer weights...")
        _weights.load(self.transformer, weights.get(PipelineComponent.TRANSFORMER.value, weights))
        self.transformer.eval()

    @property
    def vae_runner(self) -> Flux3VAE:
        """The VAE as pipeline_config.vae_mode runs it; the eager FP32 Diffusers VAE when no
        other mode was built for the current ``self.vae``."""
        runner = getattr(self, "fast_vae", None)
        if runner is None or runner.vae is not self.vae:
            runner = self.fast_vae = Flux3VAE(self.vae)
        return runner

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
        **kwargs,
    ) -> None:
        """The Qwen3-VL text encoder and its processor, the FP32 VAE (run as
        pipeline_config.vae_mode) and the scheduler."""
        skip_components = skip_components or []
        if PipelineComponent.TEXT_ENCODER not in skip_components:
            logger.info("Loading FLUX 3 text encoder...")
            self.text_encoder, self.processor = _text_encoder.load(
                os.path.join(checkpoint_dir, PipelineComponent.TEXT_ENCODER.value),
                self.dtype,
                device,
                self.levers,
            )
            if "text_rms_norm" in self.levers:
                # The exact RMSNorm op keeps the compiled encoder bitwise the eager one, so
                # warmup captures it per text window (_capture_text_encoder).
                self._text_graphs = _text_encoder.TextEncoderGraphs(
                    self.text_encoder, cat="copy_removals" in self.levers
                )
        if PipelineComponent.VAE not in skip_components:
            logger.info("Loading FLUX 3 VAE...")
            self.vae = (
                AutoencoderKLFlux2.from_pretrained(
                    os.path.join(checkpoint_dir, PipelineComponent.VAE.value),
                    torch_dtype=torch.float32,
                )
                .to(device)
                .eval()
            )
            self.fast_vae = build_flux3_vae(self.vae, self.vae_mode, device)
        if PipelineComponent.SCHEDULER not in skip_components:
            self.scheduler = flux3_scheduler()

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

    @staticmethod
    def _check_guidance(guidance_scale: Optional[float], negative_prompt: Optional[str]) -> None:
        if guidance_scale not in (None, 1.0):
            raise ValueError(
                "FLUX 3 Klein samples without classifier-free guidance; omit guidance_scale."
            )
        if negative_prompt:
            raise ValueError(
                "FLUX 3 Klein samples without classifier-free guidance and takes no "
                "negative prompt."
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
        image = req.prepared_inputs.get("references")
        if image is None and params.image_reference:
            image = [ref.content for ref in params.image_reference]
        return self.forward(
            prompts[0],
            negative_prompt=params.negative_prompt,
            height=params.height,
            width=params.width,
            num_inference_steps=params.num_inference_steps,
            guidance_scale=params.guidance_scale,
            seed=params.seed,
            image=image,
        )

    def _prepare_references(
        self,
        image: Union[None, Flux3References, ReferenceInput, Sequence[ReferenceInput]],
        height: Optional[int],
        width: Optional[int],
    ) -> Tuple[Optional[Flux3References], int, int]:
        """References and output size; an omitted side takes the first reference's, else 1024.

        A given side drops a single padded reference's crop-back; prepared references keep theirs.
        """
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
        # Runs without a capture pass have not read rank 0's Prims-TS tactics yet.
        with prims_ts.autotune_context(self.device, load=True):
            pass

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """Warm text-to-image and a same-size single-reference edit at each warmup text window."""
        reference = PIL.Image.new("RGB", (width, height), (128, 128, 128))
        references, _, _ = self._prepare_references([reference], height, width)
        self._warmup_reference_keys.add(self._reference_cache_key(height, width, references))
        if getattr(self, "fast_vae", None) is not None:
            # Compile the VAE for this output size and the reference sizes it encodes.
            self.fast_vae.warmup([(height, width)], encode=False)
            self.fast_vae.warmup([tuple(ref.shape[-2:]) for ref in references.images], decode=False)
        prompts = [self._warmup_prompt(window) for window in WARMUP_TEXT_WINDOWS]
        self._capture_text_encoder(prompts)

        def run() -> None:
            for image in (None, references):
                for prompt in prompts:
                    self.forward(
                        prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        seed=42,
                        image=image,
                    )

        if AutoTuner.get().is_tuning_mode:
            # The base warmup's tuning pass: the Prims-TS GEMMs are tuned in the eager runs
            # before any capture and saved.
            context = prims_ts.autotune_context(self.device, tune=self.rank == 0)
        else:
            # Later passes (and capture) read the saved tactics.
            context = prims_ts.autotune_context(self.device, load=True)
        with context:
            run()

    def _capture_text_encoder(self, prompts: Sequence[str]) -> None:
        """Capture the text encoder at each warmup prompt's window (once per window), before the
        warmup requests, which then replay it as requests do."""
        graphs = getattr(self, "_text_graphs", None)
        if graphs is None:
            return
        for prompt in prompts:
            # A longer prompt of the same window (other ids, mask and positions) checks that
            # the replay reads its prompt from the graph's inputs.
            check = self._tokenize(f"{prompt} check")
            captured, note = graphs.capture(*self._tokenize(prompt), checks=[check])
            (logger.info if captured else logger.warning)(f"FLUX.3 sm_107 text encoder: {note}")

    def _warmup_prompt(self, window: int) -> str:
        """The shortest prompt of repeated "warmup" words whose text window is ``window``."""
        words = ["warmup"]
        while self._tokenize(" ".join(words))[0].shape[1] < window:
            words.append("warmup")
        return " ".join(words)

    # -------------------------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------------------------

    @contextmanager
    def _temporarily_disable_cuda_graphs(self, disable: bool) -> Iterator[None]:
        """Bypass CUDA graphs for a request without discarding captured graphs."""
        runners = list(getattr(self, "_cuda_graph_runners", {}).values())
        if not disable or not runners:
            yield
            return

        previous_states = [runner.enabled for runner in runners]
        for runner in runners:
            runner.enabled = False
        try:
            yield
        finally:
            for runner, enabled in zip(runners, previous_states):
                runner.enabled = enabled

    @torch.inference_mode()
    def forward(
        self,
        prompt: str,
        *,
        negative_prompt: Optional[str] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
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
        if num_inference_steps is None:
            num_inference_steps = _DEFAULT_STEPS
        if num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}.")
        self._check_guidance(guidance_scale, negative_prompt)

        # Size checks come before any encoder runs.
        references, height, width = self._prepare_references(image, height, width)
        self.validate_resolution(height, width, 1)
        input_ids, attention_mask = self._tokenize(prompt)

        context = self._encode_prompt(input_ids, attention_mask)[0].to(self.dtype)
        conditioning = self._encode_references(references) if references is not None else None
        latents, latent_ids = self._prepare_latents(height, width, seed)

        timer.mark_denoise_start()
        # Reference count and sizes set the sequence length, so edits run outside CUDA graphs
        # instead of retaining one graph per reference shape; torch.compile stays active.
        # With edit_cuda_graph they run under the graph of their packed layout.
        bypass_graphs = references is not None and "edit_cuda_graph" not in self.levers
        with (
            self._temporarily_disable_cuda_graphs(disable=bypass_graphs),
            prims_ts.autotune_context(self.device),
        ):
            latents = self._denoise(latents, latent_ids, context, conditioning, num_inference_steps)
        timer.mark_post_start()
        crop = references.crop if references is not None else None
        output = self.decode_latents(latents, lambda x: self._decode(x, height, width, crop))
        timer.mark_end()
        if self.rank == 0:
            logger.info(
                f"FLUX 3 (V2) generated {height}x{width} with {num_inference_steps} steps and "
                f"{len(references.images) if references is not None else 0} reference(s) "
                f"in {time.time() - start:.2f}s"
            )
        return timer.fill(PipelineOutput(image=output))

    def _tokenize(self, prompt: str) -> Tuple[Tensor, Tensor]:
        """Token ids and attention mask, each [1, L], of the chat-templated, right-padded prompt."""
        return _text_encoder.tokenize(self.processor, prompt)

    def _encode_prompt(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Stacked hidden states [1, L, layers * hidden] in the text encoder's dtype: a replay of
        the window's text encoder CUDA graph when warmup captured one, else the eager encoder."""
        graphs = getattr(self, "_text_graphs", None)
        if graphs is not None:
            return graphs.encode(input_ids, attention_mask)
        return _text_encoder.encode_prompt(
            self.text_encoder, input_ids, attention_mask, cat="copy_removals" in self.levers
        )

    def _prepare_latents(self, height: int, width: int, seed: int) -> Tuple[Tensor, Tensor]:
        """Initial noise tokens [H/16 * W/16, C] in the compute dtype and their ids."""
        latent_height, latent_width = height // PATCH_SIZE, width // PATCH_SIZE
        channels = self.transformer.in_channels[IMAGE]
        generator = make_noise_generator(seed, self.device)
        # Diffusers' shape and FP32 draw; a seed matches it on the same generator device
        # (TLLM_VISUALGEN_CPU_RNG=1 matches a CPU torch.Generator).
        noise = randn_tensor(
            (1, channels, latent_height, latent_width),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        latents = noise.to(self.dtype).flatten(2).transpose(1, 2)[0].contiguous()
        return latents, _prepare_image_ids(latent_height, latent_width, self.device)

    def _encode_references(self, references: Flux3References) -> Tuple[Tensor, Tensor]:
        """Normalized packed reference tokens [N, C] and ids; references differ on the l axis."""
        vae = self.vae_runner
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
        return torch.cat(tokens).to(self.dtype), torch.cat(ids)

    def _denoise(
        self,
        latents: Tensor,
        latent_ids: Tensor,
        context: Tensor,
        conditioning: Optional[Tuple[Tensor, Tensor]],
        num_inference_steps: int,
    ) -> Tensor:
        """Flow-map Euler steps over the image tokens of one packed sample."""
        sample = {
            IMAGE: (latents, latent_ids),
            TEXT: (context, _prepare_text_ids(context.shape[0], self.device)),
        }
        if conditioning is not None:
            sample[IMAGE_COND] = conditioning
        timesteps = set_flux3_timesteps(self.scheduler, num_inference_steps, self.device)
        inputs = pack([sample], self.transformer.packed_channels).kwargs()
        call = {"layout": inputs["layout"], **self.transformer.prepare_static_inputs(**inputs)}
        for name, lengths in inputs["layout"]:
            if any(lengths):
                call[f"x_{name}"] = inputs[f"x_{name}"]

        # A flow-map step jumps to the next timestep, and the last one to zero.
        targets = torch.cat([timesteps[1:], timesteps.new_zeros(1)]) / 1000
        for step, timestep in self._profile_denoise_steps(timesteps):
            # The image flow time; larger is noisier.
            call["timestep"] = timestep / 1000
            call["x_image"] = latents.repeat(1, 1)
            call["target_timestep"] = targets[step].repeat(1)
            velocity = self.transformer(**call)[f"x_{IMAGE}"]
            latents = self.scheduler.step(velocity, timestep, latents, return_dict=False)[0]
        return latents

    def _decode(
        self,
        latents: Tensor,
        height: int,
        width: int,
        crop: Optional[Tuple[int, int, int, int]],
    ) -> Tensor:
        """Image tokens to uint8 [1, H, W, 3], cropped back to a single padded reference."""
        vae = self.vae_runner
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


# -----------------------------------------------------------------------------------------------
# Klein Base mode
# -----------------------------------------------------------------------------------------------


def _base_transformer_inputs(inputs: Dict[str, Any], prepared: Dict[str, Tensor]) -> dict:
    """V1's ``_transformer_inputs`` for this target: the packed inputs and prepared tensors a
    Klein Base step reads. A stream ``prepare_static_inputs`` computed (its
    ``_flux3_<stream>_tokens``) replaces that modality's packed tokens and its RoPE tables:
    cos and sin, as in V1, and the Prims-TS table this target adds."""
    call = {"layout": inputs["layout"], **prepared}
    for name, lengths in inputs["layout"]:
        if not any(lengths):
            continue
        prefix = f"_flux3_{name}_"
        if prefix + "tokens" in prepared:
            for table in ("cos", "sin", ROPE_TABLE_KEY):
                call.pop(prefix + table, None)
        else:
            call[f"x_{name}"] = inputs[f"x_{name}"]
    return call


class Flux3KleinBaseNvfp4Sm107Tp1Pipeline(Flux3KleinNvfp4Sm107Tp1Pipeline):
    """FLUX.3-klein-base NVFP4 on one SM107 GPU (Klein Base mode): V1 ``Flux3Pipeline``'s
    sampler. No flow map; classifier-free guidance over the prompt and the negative prompt
    (empty when omitted), packed as two samples per transformer call (one at guidance 1); 50
    steps and guidance 3.5 by default.

    The distilled pipeline's loading, references, warmup (whose requests take these defaults,
    so they warm and capture the guided two-sample layouts, as V1's do), text encoder, VAE and
    decode run unchanged. This class changes the request contract's defaults and guidance,
    ``forward`` and ``_denoise`` (V1 ``Flux3Pipeline``'s, on this target's helpers), the
    transformer (``Flux3KleinBaseTransformer``) and the CUDA graph's step-invariant inputs.
    """

    def __init__(self, pipeline_config):
        super().__init__(pipeline_config)
        notes = [
            f"levers: {', '.join(sorted(self.levers)) or 'none'}",
            "the text and reference streams run once per request, each step runs the image "
            "stream and the joint blocks on the packed samples",
            "the fused gate_up + SwiGLU + NVFP4 quantize, the Triton QK-norm + RoPE, the "
            "prebuilt RoPE tables and the fused AdaLN quantize (unless "
            "TLLM_FLUX3_SM107_FUSED_ADALN=0) run as in the distilled mode, on the packed rows",
            "two samples of one length attend as one batched SDPA (V1's equal-segment path)",
            "the text-mode overlap does not apply (no per-step text stream)",
        ]
        if "copy_removals" in self.levers:
            notes.append(
                "copy_removals: the output layer's copy removal on one-sample (guidance 1) "
                "requests only"
            )
        logger.info(
            f"{BASE_MODE_LOG}: {_BASE_DEFAULT_STEPS} steps and classifier-free guidance "
            f"{_BASE_DEFAULT_GUIDANCE} with an empty negative prompt by default, no flow map "
            f"(V1 Flux3Pipeline's sampler); {'; '.join(notes)}."
        )

    def _init_transformer(self) -> None:
        if bool(getattr(self.config, "flow_map", False)):
            raise ValueError(
                "the FLUX.3 sm_107 target's Klein Base mode expects transformer/config.json "
                "without a flow map (flux-3-image-klein-base); this checkpoint has flow_map "
                "true (Flux3DistilledModularPipeline)"
            )
        self.transformer = Flux3KleinBaseTransformer(_dit_config(self.config), self.levers)

    def _setup_cuda_graphs(self) -> None:
        super()._setup_cuda_graphs()
        runner = self._cuda_graph_runners.get(PipelineComponent.TRANSFORMER.value)
        if runner is not None and "graph_copy_skip" in self.levers:
            # Replaces the distilled set: the prepared text and reference streams are also the
            # same tensors at every step of a request.
            runner.register_reusable_inputs(_BASE_GRAPH_REUSABLE_INPUTS)

    # -------------------------------------------------------------------------------------------
    # Request contract (V1 Flux3Pipeline's)
    # -------------------------------------------------------------------------------------------

    @property
    def default_generation_params(self) -> dict:
        return {
            "height": DEFAULT_SIZE,
            "width": DEFAULT_SIZE,
            "num_inference_steps": _BASE_DEFAULT_STEPS,
            "guidance_scale": _BASE_DEFAULT_GUIDANCE,
        }

    @staticmethod
    def _resolve_guidance(guidance_scale: Optional[float], negative_prompt: Optional[str]) -> float:
        """V1 ``Flux3Pipeline._resolve_guidance`` without a flow map: omitted means 3.5, and a
        negative prompt at guidance 1 is ignored with a warning."""
        if guidance_scale is None:
            guidance_scale = _BASE_DEFAULT_GUIDANCE
        if negative_prompt and math.isclose(guidance_scale, 1.0):
            logger.warning("FLUX 3 ignores negative_prompt at guidance_scale 1 (no CFG).")
        return guidance_scale

    @staticmethod
    def _guide(prediction: Tensor, num_samples: int, guidance_scale: float) -> Tensor:
        """V1 ``Flux3Pipeline._guide`` on one GPU: ``uncond + scale * (cond - uncond)`` on the
        conditional and unconditional halves of a two-sample prediction, as three eager BF16
        ops in V1's order; a one-sample prediction as it is."""
        if num_samples != 2:
            return prediction
        conditional, unconditional = prediction.chunk(2)
        return unconditional + guidance_scale * (conditional - unconditional)

    # -------------------------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def forward(
        self,
        prompt: str,
        *,
        negative_prompt: Optional[str] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: int,
        image: Union[None, Flux3References, ReferenceInput, Sequence[ReferenceInput]] = None,
    ) -> PipelineOutput:
        """Generate one image; with up to 10 reference ``image`` inputs, an image-to-image edit.

        V1 ``Flux3Pipeline.forward``'s steps on one GPU: at guidance other than 1, the prompt
        and ``negative_prompt`` (empty when omitted) are tokenized, then encoded one after the
        other, and denoised as two packed samples (conditional first). Returns a
        PipelineOutput whose image is uint8 [1, H, W, 3] on the decoding rank.

        Most of this body repeats the distilled ``forward`` on purpose: sharing a helper with it
        would change the distilled mode's GPU-tested code.
        """
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        start = time.time()
        if not isinstance(prompt, str):
            raise ValueError("FLUX 3 takes one prompt string per request.")
        if num_inference_steps is None:
            num_inference_steps = _BASE_DEFAULT_STEPS
        if num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}.")
        guidance_scale = self._resolve_guidance(guidance_scale, negative_prompt)

        # Size checks come before any encoder runs.
        references, height, width = self._prepare_references(image, height, width)
        self.validate_resolution(height, width, 1)
        prompts = [prompt]
        if not math.isclose(guidance_scale, 1.0):
            prompts.append(negative_prompt or "")
        tokens = [self._tokenize(text) for text in prompts]

        contexts = [self._encode_prompt(ids, mask)[0].to(self.dtype) for ids, mask in tokens]
        conditioning = self._encode_references(references) if references is not None else None
        latents, latent_ids = self._prepare_latents(height, width, seed)

        timer.mark_denoise_start()
        # As in the distilled mode: edits bypass the transformer CUDA graphs unless
        # edit_cuda_graph runs them under the graph of their packed layout.
        bypass_graphs = references is not None and "edit_cuda_graph" not in self.levers
        with (
            self._temporarily_disable_cuda_graphs(disable=bypass_graphs),
            prims_ts.autotune_context(self.device),
        ):
            latents = self._denoise(
                latents,
                latent_ids,
                contexts,
                conditioning,
                num_inference_steps,
                guidance_scale,
            )
        timer.mark_post_start()
        crop = references.crop if references is not None else None
        output = self.decode_latents(latents, lambda x: self._decode(x, height, width, crop))
        timer.mark_end()
        if self.rank == 0:
            logger.info(
                f"FLUX 3 (V2) generated {height}x{width} with {num_inference_steps} steps and "
                f"{len(references.images) if references is not None else 0} reference(s) "
                f"in {time.time() - start:.2f}s"
            )
        return timer.fill(PipelineOutput(image=output))

    def _denoise(
        self,
        latents: Tensor,
        latent_ids: Tensor,
        contexts: List[Tensor],
        conditioning: Optional[Tuple[Tensor, Tensor]],
        num_inference_steps: int,
        guidance_scale: float,
    ) -> Tensor:
        """V1 ``Flux3Pipeline._denoise`` on one GPU: Euler steps over the image tokens of one
        packed sample per text context (each with the references of an edit), the text and
        reference streams prepared once, and the guided velocity of the two samples."""
        samples = []
        for context in contexts:
            sample = {
                IMAGE: (latents, latent_ids),
                TEXT: (context, _prepare_text_ids(context.shape[0], self.device)),
            }
            if conditioning is not None:
                sample[IMAGE_COND] = conditioning
            samples.append(sample)
        timesteps = set_flux3_timesteps(self.scheduler, num_inference_steps, self.device)
        inputs = pack(samples, self.transformer.packed_channels).kwargs()
        call = _base_transformer_inputs(inputs, self.transformer.prepare_static_inputs(**inputs))

        num_samples = len(samples)
        for _, timestep in self._profile_denoise_steps(timesteps):
            # The image flow time; larger is noisier. Both samples start from the same noise.
            call["timestep"] = timestep / 1000
            call["x_image"] = latents.repeat(num_samples, 1)
            prediction = self.transformer(**call)[f"x_{IMAGE}"]
            velocity = self._guide(prediction, num_samples, guidance_scale)
            latents = self.scheduler.step(velocity, timestep, latents, return_dict=False)[0]
        return latents
