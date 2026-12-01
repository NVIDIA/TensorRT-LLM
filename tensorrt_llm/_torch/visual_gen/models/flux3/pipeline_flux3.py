# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Klein pipelines for text-to-image and reference-image generation.

Klein Base samples with classifier-free guidance; Klein is a step-distilled flow map without it.
"""

import dataclasses
import functools
import math
import os
import time
from contextlib import contextmanager
from io import BytesIO
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import PIL.Image
import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.utils.torch_utils import randn_tensor
from PIL import ImageOps
from torch import Tensor, nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.visual_gen import prims_ts
from tensorrt_llm._torch.visual_gen.attention.backends.sparse.sol.predictor import (
    BLOCK_SIZE as SOL_BLOCK_SIZE,
)
from tensorrt_llm._torch.visual_gen.output import CudaPhaseTimer, PipelineOutput
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, RefSlotSpec, RoleSpec
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent, register_pipeline
from tensorrt_llm._torch.visual_gen.utils import classify_worker_error, make_noise_generator
from tensorrt_llm.logger import logger
from tensorrt_llm.media import png_decode
from tensorrt_llm.visual_gen.args import VCQuantAttentionConfig

from .packed import pack
from .transformer_flux3 import (
    IMAGE,
    IMAGE_COND,
    IMAGE_ROPE_SCALE,
    LOAD_TIME_QUANT_ALGOS,
    TEXT,
    Flux3Transformer2DModel,
)
from .variants import load_variant_weights

# Constant timestep shift of the FLUX 3 sampling recipe.
SCHEDULER_SHIFT = 6.93
DEFAULT_SIZE = 1024
# One image token covers 16 x 16 pixels: 8x VAE downsampling, then 2 x 2 latent packing.
PATCH_SIZE = 16
# Reference rules of the Diffusers Flux3ImageProcessor and BFL's reference preparation.
MAX_REFERENCES = 10
SINGLE_REFERENCE_MAX_PIXELS = 4 * 1024 * 1024
MULTI_REFERENCE_MAX_PIXELS = 1024 * 1024
MIN_REFERENCE_SIDE, MAX_REFERENCE_SIDE = 64, 4096
# Hidden states stacked along channels; 8 x 2560 is the transformer's joint_attention_dim.
HIDDEN_STATE_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
# Prompts are right-padded to a multiple of TEXT_PAD_MULTIPLE tokens, at most TEXT_MAX_TOKENS.
# The DiT attends to the padding, so the padded length is part of the conditioning.
TEXT_PAD_MULTIPLE = 80
TEXT_MAX_TOKENS = 8192
# Padding token position id; matches the transformers version FLUX 3 was trained with.
PADDING_POSITION_ID = 1
# Every padded text length is a multiple of this, so the sequence-parallel size must divide it.
TEXT_TOKEN_MULTIPLE = math.gcd(TEXT_PAD_MULTIPLE, TEXT_MAX_TOKENS)
# Text windows that warmup compiles and captures, for t2i and the edit at each resolution.
WARMUP_TEXT_WINDOWS = (TEXT_PAD_MULTIPLE, 2 * TEXT_PAD_MULTIPLE)

_DOWNLOAD_PATTERNS = [
    "modular_model_index.json",
    "transformer/*",
    # Pre-quantized transformers selected by pipeline_config.variant.
    "variants/*",
    "vae/*",
    "text_encoder/*",
    "LICENSE.md",
    "NOTICE.md",
    "README.md",
]
_COND, _UNCOND = "conditional", "unconditional"

ReferenceInput = Union[PIL.Image.Image, bytes]


@dataclasses.dataclass(frozen=True, eq=False)
class Flux3References:
    """Preprocessed reference images, each [1, 3, H, W] in [-1, 1], and the output crop box.

    ``crop`` (left, top, right, bottom) crops the output back to a single padded reference, or None.
    """

    images: Tuple[Tensor, ...]
    crop: Optional[Tuple[int, int, int, int]] = None

    @property
    def shapes(self) -> Tuple[Tuple[int, int], ...]:
        return tuple((int(image.shape[-2]), int(image.shape[-1])) for image in self.images)

    @property
    def num_tokens(self) -> int:
        return sum((h // PATCH_SIZE) * (w // PATCH_SIZE) for h, w in self.shapes)


# =============================================================================
# Reference images
# =============================================================================


# Grayscale modes deeper than 8 bits, which .convert("RGB") clips instead of rescaling.
_HIGH_BIT_DEPTH_GRAY_MODES = ("I", "I;16", "I;16B", "I;16L", "I;16N")


def load_reference_images(
    images: Union[ReferenceInput, Sequence[ReferenceInput]],
) -> List[PIL.Image.Image]:
    """Decode references as Diffusers' load_image does: EXIF orientation applied, then RGB."""
    items = list(images) if isinstance(images, (list, tuple)) else [images]
    return [_load_reference_image(index, item) for index, item in enumerate(items)]


def _load_reference_image(index: int, item: ReferenceInput) -> PIL.Image.Image:
    if not isinstance(item, (bytes, PIL.Image.Image)):
        raise ValueError(
            "FLUX 3 reference images must be PIL images or encoded bytes; "
            f"item {index} is {type(item).__name__}."
        )
    try:
        image = PIL.Image.open(BytesIO(item)) if isinstance(item, bytes) else item
        if image.mode in _HIGH_BIT_DEPTH_GRAY_MODES:
            raise ValueError(
                f"FLUX 3 reference image {index} is {image.mode} (16- or 32-bit grayscale), "
                "which RGB conversion would clip; rescale it to 8 bits first."
            )
        return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, PIL.Image.DecompressionBombError) as exc:
        raise ValueError(f"Unable to decode FLUX 3 reference image {index}: {exc}") from exc


def _single_reference_size(width: int, height: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """(fitted, canvas) sizes as (width, height); the canvas is the fitted size on the token grid."""
    scale = min(
        1.0,
        math.sqrt(SINGLE_REFERENCE_MAX_PIXELS / (width * height)),
        MAX_REFERENCE_SIDE / max(width, height),
    )
    while True:
        fitted = (max(1, round(width * scale)), max(1, round(height * scale)))
        canvas = tuple(
            min(MAX_REFERENCE_SIDE, max(MIN_REFERENCE_SIDE, -(-side // PATCH_SIZE) * PATCH_SIZE))
            for side in fitted
        )
        if canvas[0] * canvas[1] <= SINGLE_REFERENCE_MAX_PIXELS:
            return fitted, canvas
        # Rounding up to the grid can push the canvas over the cap; back off until it fits.
        scale *= 0.995


def _pad_single_reference(
    image: PIL.Image.Image,
) -> Tuple[PIL.Image.Image, Optional[Tuple[int, int, int, int]]]:
    """Fit a single reference and reflect-pad it, centered, to its canvas; returns the image box."""
    fitted, (canvas_width, canvas_height) = _single_reference_size(*image.size)
    if fitted != image.size:
        image = image.resize(fitted, PIL.Image.Resampling.LANCZOS)
    if (canvas_width, canvas_height) == image.size:
        return image, None
    left, top = (canvas_width - image.width) // 2, (canvas_height - image.height) // 2
    padding = (
        (top, canvas_height - image.height - top),
        (left, canvas_width - image.width - left),
        (0, 0),
    )
    # Reflection excludes the edge pixel, so references smaller than a token are mirrored.
    mode = "reflect" if min(image.size) > PATCH_SIZE else "symmetric"
    padded = PIL.Image.fromarray(np.pad(np.asarray(image), padding, mode=mode))
    return padded, (left, top, left + image.width, top + image.height)


def _crop_multi_reference(image: PIL.Image.Image) -> PIL.Image.Image:
    """Fit one reference of several under 1 MP (sides floored) and center-crop it to the grid."""
    width, height = image.size
    if width * height > MULTI_REFERENCE_MAX_PIXELS:
        scale = math.sqrt(MULTI_REFERENCE_MAX_PIXELS / (width * height))
        width, height = int(width * scale), int(height * scale)
        image = image.resize((width, height), PIL.Image.Resampling.LANCZOS)
    crop_width = width // PATCH_SIZE * PATCH_SIZE
    crop_height = height // PATCH_SIZE * PATCH_SIZE
    if not crop_width or not crop_height:
        raise ValueError(
            f"Each reference of a FLUX 3 multi-reference edit needs sides of at least "
            f"{PATCH_SIZE} pixels, got {width} x {height}."
        )
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))


def _image_to_tensor(image: PIL.Image.Image) -> Tensor:
    """RGB image to [1, 3, H, W] in [-1, 1], with the Diffusers VaeImageProcessor arithmetic."""
    array = np.array(image).astype(np.float32) / 255.0
    return (2.0 * torch.from_numpy(array).permute(2, 0, 1)[None] - 1.0).contiguous()


def preprocess_references(images: Sequence[PIL.Image.Image]) -> Flux3References:
    """Fit one reference to a 16-pixel canvas of at most 4 MP (sides 64-4096) and reflect-pad it,
    or fit each of several under 1 MP and center-crop it to the grid, as Diffusers and BFL do.
    """
    if not images:
        raise ValueError("FLUX 3 image-to-image needs at least one reference image.")
    if len(images) > MAX_REFERENCES:
        raise ValueError(
            f"FLUX 3 accepts at most {MAX_REFERENCES} reference images, got {len(images)}."
        )
    if len(images) == 1:
        image, crop = _pad_single_reference(images[0])
        return Flux3References((_image_to_tensor(image),), crop)
    return Flux3References(tuple(_image_to_tensor(_crop_multi_reference(i)) for i in images))


# GPU decode of PNG references, used only where its result is provably the PIL path's:
# - png_decode takes only 8-bit RGB non-interlaced PNGs without EXIF or text chunks, so
#   exif_transpose and convert("RGB") are identities, and its pixels are bitwise PIL's;
# - only references that need no LANCZOS resize take it (a single one whose fitted size is its
#   own size, one of several within 1 MP). Padding gathers along np.pad of the index ranges
#   (np.pad only copies elements, so this is the same array) and the multi crop is a slice;
# - the [-1, 1] values come from a 256-entry table computed by _image_to_tensor itself.
# Every other reference is decoded and preprocessed by PIL.


@functools.lru_cache(maxsize=None)
def _pixel_value_table() -> Tensor:
    """_image_to_tensor's float32 value of every uint8 level, [256]."""
    levels = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(1, 256, 3)
    return _image_to_tensor(PIL.Image.fromarray(levels))[0, 0, 0].clone()


_DEVICE_VALUE_TABLES: Dict[torch.device, Tensor] = {}


def _hwc_to_tensor(hwc: Tensor) -> Tensor:
    """uint8 [H, W, 3] to _image_to_tensor's float32 [1, 3, H, W], on hwc's device."""
    table = _DEVICE_VALUE_TABLES.get(hwc.device)
    if table is None:
        table = _DEVICE_VALUE_TABLES[hwc.device] = _pixel_value_table().to(hwc.device)
    return table[hwc.long()].permute(2, 0, 1)[None].contiguous()


def _pad_indices(size: int, before: int, after: int, mode: str, device: torch.device) -> Tensor:
    return torch.from_numpy(np.pad(np.arange(size), (before, after), mode=mode)).to(device)


def _pad_single_reference_hwc(hwc: Tensor) -> Tuple[Tensor, Optional[Tuple[int, int, int, int]]]:
    """_pad_single_reference of a reference that needs no resize, on hwc's device."""
    height, width = hwc.shape[:2]
    _, (canvas_width, canvas_height) = _single_reference_size(width, height)
    if (canvas_width, canvas_height) == (width, height):
        return hwc, None
    left, top = (canvas_width - width) // 2, (canvas_height - height) // 2
    mode = "reflect" if min(width, height) > PATCH_SIZE else "symmetric"
    rows = _pad_indices(height, top, canvas_height - height - top, mode, hwc.device)
    cols = _pad_indices(width, left, canvas_width - width - left, mode, hwc.device)
    return hwc.index_select(0, rows).index_select(1, cols), (left, top, left + width, top + height)


def _crop_multi_reference_hwc(hwc: Tensor) -> Tensor:
    """_crop_multi_reference of a reference within 1 MP and at least 16 x 16 (no resize)."""
    height, width = hwc.shape[:2]
    crop_width, crop_height = width // PATCH_SIZE * PATCH_SIZE, height // PATCH_SIZE * PATCH_SIZE
    left, top = (width - crop_width) // 2, (height - crop_height) // 2
    return hwc[top : top + crop_height, left : left + crop_width]


def _decode_reference_on_device(
    item: ReferenceInput, single: bool, device: torch.device
) -> Optional[Tensor]:
    """uint8 [H, W, 3] pixels of an in-scope PNG on ``device``, or None for the PIL path."""
    if not isinstance(item, bytes):
        return None
    size = png_decode.png_rgb8_size(item)
    if size is None:
        return None
    width, height = size
    if single:
        if _single_reference_size(width, height)[0] != (width, height):
            return None
    elif width * height > MULTI_REFERENCE_MAX_PIXELS:
        return None
    return png_decode.decode_png_rgb8_to_device(item, device)


def prepare_references(
    images: Union[ReferenceInput, Sequence[ReferenceInput]],
    device: Optional[torch.device] = None,
) -> Flux3References:
    """``preprocess_references(load_reference_images(images))``, decoding PNGs on a CUDA device.

    References the GPU decode takes are returned on ``device``, the others on the CPU (as
    preprocess_references returns them); their values are the same either way.
    """
    items = list(images) if isinstance(images, (list, tuple)) else [images]
    device = torch.device(device) if device is not None else None
    if device is None or device.type != "cuda" or not 1 <= len(items) <= MAX_REFERENCES:
        return preprocess_references(load_reference_images(items))
    single = len(items) == 1
    # Decode every reference first, as load_reference_images does, so errors keep their order.
    decoded = []
    for index, item in enumerate(items):
        hwc = _decode_reference_on_device(item, single, device)
        decoded.append(hwc if hwc is not None else _load_reference_image(index, item))
    if single:
        (image,) = decoded
        if isinstance(image, Tensor):
            hwc, crop = _pad_single_reference_hwc(image)
            return Flux3References((_hwc_to_tensor(hwc),), crop)
        image, crop = _pad_single_reference(image)
        return Flux3References((_image_to_tensor(image),), crop)
    return Flux3References(
        tuple(
            _hwc_to_tensor(_crop_multi_reference_hwc(image))
            if isinstance(image, Tensor)
            else _image_to_tensor(_crop_multi_reference(image))
            for image in decoded
        )
    )


# =============================================================================
# Scheduler, positions and latent layout
# =============================================================================


def flux3_scheduler() -> FlowMatchEulerDiscreteScheduler:
    """Flow-match Euler scheduler with the FLUX 3 constant shift."""
    return FlowMatchEulerDiscreteScheduler(shift=SCHEDULER_SHIFT)


def set_flux3_timesteps(
    scheduler: FlowMatchEulerDiscreteScheduler, num_inference_steps: int, device: torch.device
) -> Tensor:
    """Set shifted linear sigmas from 1 down to 1/N; returns the timesteps (sigmas x 1000)."""
    sigmas = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps)
    scheduler.set_timesteps(sigmas=sigmas, device=device)
    scheduler.set_begin_index(0)
    return scheduler.timesteps


def padded_text_length(
    num_tokens: int, pad_multiple: int = TEXT_PAD_MULTIPLE, max_tokens: int = TEXT_MAX_TOKENS
) -> int:
    """Window of a prompt with ``num_tokens`` tokens: rounded up to ``pad_multiple``, capped."""
    return min(math.ceil(num_tokens / pad_multiple) * pad_multiple, max_tokens)


def trim_for_text(model: nn.Module, last_layer: int) -> None:
    """Keep a Qwen3-VL model's first ``last_layer`` decoder layers and drop its vision tower.

    A cut model's final norm becomes Identity, so hidden_states[last_layer] stays un-normed.
    """
    language_model = model.model.language_model
    num_layers = len(language_model.layers)
    if not 1 <= last_layer <= num_layers:
        raise ValueError(f"FLUX 3 text encoder layer {last_layer} is not in 1..{num_layers}")
    if last_layer < num_layers:
        language_model.layers = language_model.layers[:last_layer]
        language_model.norm = nn.Identity()
    # FLUX 3 encodes text only; the vision tower is never called.
    model.model.visual = None


def _prepare_image_ids(height: int, width: int, device: torch.device, l_coord: int = 0) -> Tensor:
    """(t, h, w, l) ids [height * width, 4] of a token grid, h and w scaled for RoPE."""
    ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(height), torch.arange(width), torch.tensor([l_coord])
    ).float()
    ids[:, 1:3] *= IMAGE_ROPE_SCALE
    return ids.to(device)


def _prepare_text_ids(length: int, device: torch.device) -> Tensor:
    """(t, h, w, l) ids [length, 4] of text tokens, which advance along l."""
    ids = torch.zeros(length, 4, device=device)
    ids[:, 3] = torch.arange(length, device=device)
    return ids


def _patchify_latents(latents: Tensor) -> Tensor:
    """VAE latents [B, C, H, W] to packed latents [B, 4C, H / 2, W / 2]."""
    batch, channels, height, width = latents.shape
    latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
    return latents.permute(0, 1, 3, 5, 2, 4).reshape(batch, channels * 4, height // 2, width // 2)


def _unpatchify_latents(latents: Tensor) -> Tensor:
    """Packed latents [B, 4C, H, W] to VAE latents [B, C, 2H, 2W]."""
    batch, channels, height, width = latents.shape
    latents = latents.reshape(batch, channels // 4, 2, 2, height, width)
    return latents.permute(0, 1, 4, 2, 5, 3).reshape(batch, channels // 4, height * 2, width * 2)


def _transformer_inputs(inputs: Dict[str, Any], prepared: Dict[str, Tensor]) -> Dict[str, Any]:
    """The packed inputs and prepared tensors the transformer forward reads.

    A prepared stream replaces its modality's raw tokens and RoPE tables.
    """
    call = {"layout": inputs["layout"], **prepared}
    for name, lengths in inputs["layout"]:
        if not any(lengths):
            continue
        if f"_flux3_{name}_tokens" in prepared:
            del call[f"_flux3_{name}_cos"], call[f"_flux3_{name}_sin"]
        else:
            call[f"x_{name}"] = inputs[f"x_{name}"]
    return call


# =============================================================================
# Pipelines
# =============================================================================


@register_pipeline(
    "Flux3ModularPipeline",
    hf_ids=["black-forest-labs/flux-3-image-klein-base"],
    defaults={"variant": None},
    download_patterns=_DOWNLOAD_PATTERNS,
    doc="Black Forest Labs FLUX 3 Klein Base (text-to-image and reference-image generation).",
)
class Flux3Pipeline(BasePipeline):
    """FLUX 3 Klein Base: classifier-free guidance over packed per-sample prompts and references."""

    supports_image_edit = True
    derive_output_size_from_reference = True
    flow_map = False
    default_num_inference_steps = 50
    default_guidance_scale: Optional[float] = 3.5

    def __init__(self, pipeline_config):
        self._check_pipeline_config(pipeline_config)
        super().__init__(pipeline_config)
        self.processor: Optional[Any] = None
        self._warmup_reference_keys: Set[tuple] = set()

    @classmethod
    def _check_pipeline_config(cls, config: Any) -> None:
        """Reject checkpoints and features this pipeline does not support, before weights load."""
        flow_map = bool(getattr(config.primary_pretrained_config, "flow_map", False))
        if flow_map != cls.flow_map:
            expected = "Flux3DistilledModularPipeline" if flow_map else "Flux3ModularPipeline"
            raise ValueError(
                f"{cls.__name__} expects transformer/config.json flow_map={cls.flow_map}, "
                f"got {flow_map}; set the manifest _class_name to {expected}."
            )
        if config.cpu_offload_config.enable:
            raise ValueError(
                "FLUX 3 does not support CPU offloading; set cpu_offload_config.enable to false."
            )
        cache = config.cache
        if cache is not None and cache.cache_backend != "cache_dit":
            raise ValueError(
                f"FLUX 3 has no {cache.cache_backend} coefficients; set "
                "cache_config.cache_backend to cache_dit or remove cache_config."
            )
        if cache is not None and cache.enable_separate_cfg:
            raise ValueError(
                "FLUX 3 runs all CFG samples in one transformer call per step; "
                "leave cache_config.enable_separate_cfg unset."
            )
        if cache is not None and config.cuda_graph.enable:
            # Capture would freeze one per-step cache decision into every replay.
            raise ValueError(
                "FLUX 3 Cache-DiT decides on the host each step, which CUDA graph replay "
                "skips; set cuda_graph_config.enable to false or remove cache_config."
            )
        sparse = config.attention.sparse_attention_config
        if sparse is not None and sparse.algorithm == "vsa":
            raise ValueError(
                "Video Sparse Attention (sparse_attention_config.algorithm='vsa') is "
                "only supported by the Wan 2.1 T2V 14B (720P) pipeline. Remove "
                "sparse_attention_config for FLUX 3."
            )
        quant_algo = config.quant_config.quant_algo
        if config.dynamic_weight_quant and quant_algo not in (None, *LOAD_TIME_QUANT_ALGOS):
            raise ValueError(
                "FLUX 3 quantizes BF16 weights on load with quant_config.quant_algo "
                f"{', '.join(LOAD_TIME_QUANT_ALGOS)}, got {quant_algo}."
            )
        if (
            config.attention.quant_attention_config is not None
            and config.attention.backend == "TRTLLM"
            and config.torch_compile.enable
            and config.cuda_graph.enable
        ):
            raise ValueError(
                "FLUX 3 quantized TRTLLM attention does not support torch_compile_config together "
                "with cuda_graph_config: compiled PrimTS cache-free attention is not planned "
                "before CUDA graph capture. Disable torch_compile_config.enable or "
                "cuda_graph_config.enable."
            )
        vgm = config.visual_gen_mapping
        if config.runtime_lora is not None and vgm is not None and vgm.tp_size > 1:
            raise ValueError(
                "FLUX 3 runtime LoRA does not support tensor parallelism; set "
                "parallel_config.tp_size to 1 or remove runtime_lora_config."
            )
        if flow_map and vgm is not None and vgm.cfg_size > 1:
            raise ValueError(
                "FLUX 3 Klein samples without classifier-free guidance, so CFG parallelism "
                "does not apply; set parallel_config.cfg_size to 1."
            )
        if vgm is not None and vgm.cp_size > 1:
            raise ValueError(
                "FLUX 3 does not support Ring Attention or Attention2D; set "
                "parallel_config.ring_size to 1 and attn2d_size to [1, 1]."
            )
        seq_size = vgm.seq_size if vgm is not None else 1
        if seq_size > 1 and sparse is not None and sparse.algorithm == "sol_attn":
            raise ValueError(
                f"FLUX 3 SOL-Attn routes {SOL_BLOCK_SIZE}-token blocks of each sample's token "
                "order, which Ulysses changes; set parallel_config.ulysses_size to 1 or remove "
                "sparse_attention_config."
            )
        quant = config.attention.quant_attention_config
        if seq_size > 1 and isinstance(quant, VCQuantAttentionConfig) and not quant.repair_budget:
            raise ValueError(
                "FLUX 3 VC-Attention tile means group the image tokens that lead each sample's "
                "token order, which Ulysses changes; set parallel_config.ulysses_size to 1 or "
                "quant_attention_config.repair_budget above 0."
            )
        num_heads = config.primary_pretrained_config.num_attention_heads
        # Ulysses splits attention heads, and every padded prompt window, across its ranks.
        max_size = math.gcd(TEXT_TOKEN_MULTIPLE, num_heads)
        if max_size % seq_size:
            sizes = [str(size) for size in range(1, max_size + 1) if max_size % size == 0]
            choices = sizes[0] if len(sizes) == 1 else f"{', '.join(sizes[:-1])} or {sizes[-1]}"
            raise ValueError(
                f"FLUX 3 Ulysses splits {num_heads} attention heads and prompts padded to "
                f"multiples of {TEXT_PAD_MULTIPLE} tokens (at most {TEXT_MAX_TOKENS}) across "
                f"ranks, so ulysses_size must be {choices}; got {seq_size}."
            )

    # -------------------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------------------

    def _init_transformer(self) -> None:
        self.transformer = Flux3Transformer2DModel(
            self.pipeline_config.model_configs[PipelineComponent.TRANSFORMER.value]
        )

    def load_transformer_weights(self, checkpoint_dir: str) -> Dict[str, Any]:
        """The Diffusers transformer weights, or those of the selected pre-quantized variant."""
        variant = self.pipeline_config.extra_attrs.get("variant")
        if variant is None:
            return super().load_transformer_weights(checkpoint_dir)
        return load_variant_weights(
            checkpoint_dir, variant, self.transformer.checkpoint_quantization(), self.mapping
        )

    def load_weights(self, weights: Dict[str, Any]) -> None:
        self.transformer.load_weights(weights.get(PipelineComponent.TRANSFORMER.value, weights))
        self.transformer.eval()

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
    ) -> None:
        """Load the Qwen3-VL text encoder and its processor, the FP32 VAE and the scheduler."""
        skip_components = skip_components or []
        if PipelineComponent.TEXT_ENCODER not in skip_components:
            logger.info("Loading FLUX 3 text encoder...")
            text_encoder_dir = os.path.join(checkpoint_dir, PipelineComponent.TEXT_ENCODER.value)
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                text_encoder_dir, dtype=self.dtype
            )
            # Trimmed on the host, so the dropped layers and vision tower never reach the GPU.
            trim_for_text(text_encoder, max(HIDDEN_STATE_LAYERS))
            self.processor = AutoProcessor.from_pretrained(text_encoder_dir)
            self.text_encoder = text_encoder.to(device).eval()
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
        if PipelineComponent.SCHEDULER not in skip_components:
            self.scheduler = flux3_scheduler()

    # -------------------------------------------------------------------------
    # Request contract
    # -------------------------------------------------------------------------

    @property
    def default_generation_params(self) -> dict:
        params = {
            "height": DEFAULT_SIZE,
            "width": DEFAULT_SIZE,
            "num_inference_steps": self.default_num_inference_steps,
        }
        if self.default_guidance_scale is not None:
            params["guidance_scale"] = self.default_guidance_scale
        return params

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
        self._check_token_counts({"target": (height // PATCH_SIZE) * (width // PATCH_SIZE)})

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
        # Only sizes the caller set count; default_params' filled-in 1024 leaves edits to the reference.
        given = params.model_fields_set
        references, params.height, params.width = self._prepare_references(
            [ref.content for ref in params.image_reference],
            params.height if "height" in given else None,
            params.width if "width" in given else None,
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

    # -------------------------------------------------------------------------
    # Warmup
    # -------------------------------------------------------------------------

    def warmup(self) -> None:
        # PNG references decode on the GPU; compile its kernels now, not in the first edit.
        png_decode.warmup(self.device)
        self._warmup_reference_keys = set()
        super().warmup()
        self._warmed_up_shapes |= self._warmup_reference_keys
        # Runs without a capture pass have not read rank 0's Prims-TS tactics yet.
        with prims_ts.autotune_context(self.device, load=True):
            pass

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """Warm text-to-image and a same-size single-reference edit at each warmup text window.

        Klein Base pairs each window with the 80-token empty negative prompt: (80, 80), (160, 80).
        """
        reference = PIL.Image.new("RGB", (width, height), (128, 128, 128))
        references, _, _ = self._prepare_references([reference], height, width)
        images = [None]
        try:
            self._check_token_counts({"reference": references.num_tokens})
        except ValueError:
            # Ulysses cannot split this refit reference, so a same-size edit is rejected anyway.
            pass
        else:
            self._warmup_reference_keys.add(self._reference_cache_key(height, width, references))
            images.append(references)
        prompts = [self._warmup_prompt(window) for window in WARMUP_TEXT_WINDOWS]

        def run() -> None:
            for image in images:
                for prompt in prompts:
                    self.forward(
                        prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        seed=42,
                        image=image,
                    )

        if prims_ts.autotune_enabled() and AutoTuner.get().is_tuning_mode:
            # The base warmup's tuning pass: rank 0 tunes the Prims-TS GEMMs in the eager runs
            # before any capture and saves them; the other ranks keep the defaults until then.
            context = prims_ts.autotune_context(self.device, tune=self.rank == 0)
        else:
            # Later passes (and capture) read rank 0's tactics, so every rank uses the same ones.
            context = prims_ts.autotune_context(self.device, load=True)
        with context:
            run()

    def _warmup_prompt(self, window: int) -> str:
        """The shortest prompt of repeated "warmup" words whose text window is ``window``."""
        words = ["warmup"]
        while self._tokenize(" ".join(words))[0].shape[1] < window:
            words.append("warmup")
        return " ".join(words)

    # -------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------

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
            references = prepare_references(image, self.device)
            if height is not None or width is not None:
                references = dataclasses.replace(references, crop=None)
        reference_height, reference_width = references.shapes[0]
        return references, height or reference_height, width or reference_width

    @property
    def _sequence_parallel_size(self) -> int:
        vgm = self.pipeline_config.visual_gen_mapping
        return vgm.seq_size if vgm is not None else 1

    def _check_token_counts(self, token_counts: Dict[str, int]) -> None:
        """Reject token counts that sequence parallelism or SOL-Attn cannot split."""
        size = self._sequence_parallel_size
        sparse = self.pipeline_config.attention.sparse_attention_config
        sol = sparse is not None and sparse.algorithm == "sol_attn"
        for modality, count in token_counts.items():
            if count % size:
                raise ValueError(
                    f"FLUX 3 sequence parallelism splits each sample's {modality} tokens across "
                    f"{size} ranks, but this request has {count} {modality} tokens; an image "
                    f"token covers {PATCH_SIZE} x {PATCH_SIZE} pixels."
                )
            if sol and count <= SOL_BLOCK_SIZE:
                raise ValueError(
                    f"FLUX 3 SOL-Attn needs more than {SOL_BLOCK_SIZE} {modality} tokens, "
                    f"but this request has {count}; an image token covers "
                    f"{PATCH_SIZE} x {PATCH_SIZE} pixels."
                )

    def _resolve_guidance(
        self, guidance_scale: Optional[float], negative_prompt: Optional[str]
    ) -> float:
        if self.flow_map:
            if guidance_scale not in (None, 1.0):
                raise ValueError(
                    "FLUX 3 Klein samples without classifier-free guidance; omit guidance_scale."
                )
            if negative_prompt:
                raise ValueError(
                    "FLUX 3 Klein samples without classifier-free guidance and takes no "
                    "negative prompt."
                )
            return 1.0
        if guidance_scale is None:
            guidance_scale = self.default_guidance_scale
        if negative_prompt and math.isclose(guidance_scale, 1.0):
            logger.warning("FLUX 3 ignores negative_prompt at guidance_scale 1 (no CFG).")
        return guidance_scale

    def _cfg_samples(self, guidance_scale: float) -> Tuple[Tuple[str, ...], bool]:
        """Samples this rank runs and whether the CFG ranks exchange their predictions."""
        if self.flow_map or math.isclose(guidance_scale, 1.0):
            return (_COND,), False
        vgm = self.pipeline_config.visual_gen_mapping
        if vgm is not None and vgm.cfg_size >= 2:
            return ((_COND,) if vgm.is_cfg_conditional else (_UNCOND,)), True
        return (_COND, _UNCOND), False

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
            num_inference_steps = self.default_num_inference_steps
        if num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}.")
        guidance_scale = self._resolve_guidance(guidance_scale, negative_prompt)

        # Size and token checks come before any encoder runs.
        references, height, width = self._prepare_references(image, height, width)
        self.validate_resolution(height, width, 1)
        if references is not None:
            self._check_token_counts({"reference": references.num_tokens})
        samples, cfg_parallel = self._cfg_samples(guidance_scale)
        prompts = {_COND: prompt, _UNCOND: negative_prompt or ""}
        # CFG ranks encode both prompts, as BasePipeline does, and keep only their own.
        encoded = (_COND, _UNCOND) if cfg_parallel else samples
        tokens = {sample: self._tokenize(prompts[sample]) for sample in encoded}
        self._check_token_counts(
            {f"{sample} text": ids.shape[1] for sample, (ids, _) in tokens.items()}
        )

        contexts = []
        for sample, (ids, mask) in tokens.items():
            context = self._encode_prompt(ids, mask)[0].to(self.dtype)
            if sample in samples:
                contexts.append(context)
        conditioning = self._encode_references(references) if references is not None else None
        latents, latent_ids = self._prepare_latents(height, width, seed)

        timer.mark_denoise_start()
        # Reference count and sizes set the sequence length, so edits run outside CUDA graphs
        # instead of retaining one graph per reference shape; torch.compile stays active.
        with (
            self._temporarily_disable_cuda_graphs(disable=references is not None),
            prims_ts.autotune_context(self.device),
        ):
            latents = self._denoise(
                latents,
                latent_ids,
                contexts,
                conditioning,
                num_inference_steps,
                guidance_scale,
                cfg_parallel,
            )
        if not self._is_warmup:
            # Warmup tunes or loads the tactics; checked after the GEMMs ran.
            prims_ts.warn_if_untuned(self.device)
        timer.mark_post_start()
        crop = references.crop if references is not None else None
        output = self.decode_latents(latents, lambda x: self._decode(x, height, width, crop))
        timer.mark_end()
        if self.rank == 0:
            logger.info(
                f"FLUX 3 generated {height}x{width} with {num_inference_steps} steps and "
                f"{len(references.images) if references is not None else 0} reference(s) "
                f"in {time.time() - start:.2f}s"
            )
        return timer.fill(PipelineOutput(image=output))

    def _tokenize(self, prompt: str) -> Tuple[Tensor, Tensor]:
        """Token ids and attention mask, each [1, L], of the chat-templated, right-padded prompt."""
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokenizer = self.processor.tokenizer
        num_tokens = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=TEXT_MAX_TOKENS
        )["input_ids"].shape[1]
        length = padded_text_length(num_tokens)
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            padding_side="right",
            truncation=True,
            max_length=length,
        )
        return inputs["input_ids"], inputs["attention_mask"]

    @torch.inference_mode()
    def _encode_prompt(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Stacked HIDDEN_STATE_LAYERS hidden states [1, L, layers * hidden], text encoder dtype."""
        device = self.text_encoder.device
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        position_ids = torch.arange(input_ids.shape[1], device=device)[None].masked_fill(
            attention_mask == 0, PADDING_POSITION_ID
        )
        output = self.text_encoder.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        stacked = torch.stack([output.hidden_states[k] for k in HIDDEN_STATE_LAYERS], dim=1)
        stacked = stacked.to(self.text_encoder.dtype)
        batch, num_layers, length, hidden = stacked.shape
        return stacked.permute(0, 2, 1, 3).reshape(batch, length, num_layers * hidden)

    def _prepare_latents(self, height: int, width: int, seed: int) -> Tuple[Tensor, Tensor]:
        """Initial noise tokens [H/16 * W/16, C] in the compute dtype and their ids."""
        latent_height, latent_width = height // PATCH_SIZE, width // PATCH_SIZE
        channels = self.transformer.content_channels[IMAGE]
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
        vae = self.vae
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(self.device, vae.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
            self.device, vae.dtype
        )
        tokens, ids = [], []
        for index, image in enumerate(references.images):
            latents = vae.encode(image.to(self.device, vae.dtype)).latent_dist.mode()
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
        contexts: List[Tensor],
        conditioning: Optional[Tuple[Tensor, Tensor]],
        num_inference_steps: int,
        guidance_scale: float,
        cfg_parallel: bool,
    ) -> Tensor:
        """Euler steps over the image tokens of one packed sample per text context."""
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
        prepared = self.transformer.prepare_static_inputs(**inputs, timestep=timesteps[0] / 1000)
        call = _transformer_inputs(inputs, prepared)

        num_samples = len(samples)
        targets = None
        if self.flow_map:
            # A flow-map step jumps to the next timestep, and the last one to zero.
            targets = torch.cat([timesteps[1:], timesteps.new_zeros(1)]) / 1000
        cache_acc = getattr(self, "cache_accelerator", None)
        if cache_acc is not None and cache_acc.is_enabled():
            cache_acc.refresh(len(timesteps))
        for step, timestep in self._profile_denoise_steps(timesteps):
            # The image flow time, also read by attention; larger is noisier.
            call["timestep"] = timestep / 1000
            call["x_image"] = latents.repeat(num_samples, 1)
            if targets is not None:
                call["target_timestep"] = targets[step].repeat(num_samples)
            prediction = self.transformer(**call)[f"x_{IMAGE}"]
            velocity = self._guide(prediction, num_samples, guidance_scale, cfg_parallel)
            latents = self.scheduler.step(velocity, timestep, latents, return_dict=False)[0]
        if cache_acc is not None and cache_acc.is_enabled() and self.rank == 0:
            stats = cache_acc.get_stats()
            if stats:
                logger.info(f"Cache-DiT stats: {stats}")
        return latents

    def _guide(
        self, prediction: Tensor, num_samples: int, guidance_scale: float, cfg_parallel: bool
    ) -> Tensor:
        """Classifier-free guidance, uncond + scale * (cond - uncond), as in Diffusers."""
        if cfg_parallel:
            vgm = self.pipeline_config.visual_gen_mapping
            gathered = [torch.empty_like(prediction) for _ in range(vgm.cfg_size)]
            dist.all_gather(gathered, prediction.contiguous(), group=vgm.cfg_group)
            conditional, unconditional = gathered[0], gathered[1]
        elif num_samples == 2:
            conditional, unconditional = prediction.chunk(2)
        else:
            return prediction
        return unconditional + guidance_scale * (conditional - unconditional)

    def _decode(
        self,
        latents: Tensor,
        height: int,
        width: int,
        crop: Optional[Tuple[int, int, int, int]],
    ) -> Tensor:
        """Image tokens to uint8 [1, H, W, 3], cropped back to a single padded reference."""
        vae = self.vae
        latents = latents.reshape(1, height // PATCH_SIZE, width // PATCH_SIZE, -1)
        latents = latents.permute(0, 3, 1, 2)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
            latents.device, latents.dtype
        )
        latents = _unpatchify_latents(latents * std + mean)
        image = vae.decode(latents.to(vae.dtype), return_dict=False)[0]
        if crop is not None:
            left, top, right, bottom = crop
            image = image[..., top:bottom, left:right]
        image = (image * 0.5 + 0.5).clamp(0, 1)
        return (image.permute(0, 2, 3, 1) * 255).round().to(torch.uint8)


@register_pipeline(
    "Flux3DistilledModularPipeline",
    hf_ids=["black-forest-labs/flux-3-image-klein"],
    defaults={"variant": None},
    download_patterns=_DOWNLOAD_PATTERNS,
    doc="Black Forest Labs FLUX 3 Klein, step-distilled (text-to-image and reference-image "
    "generation).",
)
class Flux3DistilledPipeline(Flux3Pipeline):
    """FLUX 3 Klein: a step-distilled flow map, sampled without classifier-free guidance."""

    flow_map = True
    default_num_inference_steps = 16
    default_guidance_scale = None
