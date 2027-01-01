# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
import copy
import json
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
import torch.nn as nn
import transformers
from blake3 import blake3
from einops import rearrange as einops_rearrange
from PIL import Image

from tensorrt_llm._torch.models.checkpoints import NemotronHHfWeightMapper
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
)
from tensorrt_llm.inputs.multimodal_data import serialize_item

from ...inputs import (
    AudioData,
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    TextPrompt,
    TokensPrompt,
    compute_retained_tokens_count,
    compute_retention_mask,
    register_input_processor,
    support_multimodal_disaggregated,
)
from ...inputs.tokenization import MediaTokenizer, _tokenize_text
from ...logger import logger
from ...sampling_params import SamplingParams
from ...tokenizer import TransformersTokenizer
from ..attention.backends import AttentionMetadata
from ..model_config import ModelConfig
from ..peft.lora.config import LoraConfig
from ..peft.lora.ownership import DecoderLoraOwner
from ..speculative import SpecMetadata
from .modeling_auto import AutoModelForCausalLM
from .modeling_multimodal_mixin import (
    EncoderGroup,
    MultimodalModelMixin,
    encode_multimodal_by_groups,
)
from .modeling_multimodal_utils import (
    filter_mm_token_from_input_ids,
    find_input_mm_embeds,
    fuse_input_embeds,
    get_attached_multimodal_embeddings,
    get_multimodal_embeddings,
    has_raw_multimodal_payload,
)
from .modeling_nemotron_h import NemotronHForCausalLM
from .modeling_parakeet import ParakeetExtractor, ProjectedParakeet
from .modeling_radio import RADIOVisionModel, calc_seq_len, calc_seq_lens, radio_prefix_token_counts
from .modeling_utils import (
    register_auto_model,
    register_vision_encoder,
    resolve_text_recurrent_state_dtype,
)

if TYPE_CHECKING:
    from transformers.image_processing_utils import BatchFeature

    from tensorrt_llm._torch.recurrent_state_spec import RecurrentStateSpec
    from tensorrt_llm.llmapi.llm_args import (
        MultimodalConfig,
        MultimodalEncoderCudaGraphConfig,
        TorchLlmArgs,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig

    class _NemotronImageProcessor(Protocol):
        max_num_tiles: int
        use_thumbnail: bool

        def __call__(
            self, *, images: list[Image.Image | torch.Tensor], return_tensors: str
        ) -> BatchFeature: ...


# Set max_num_tiles to 1 for video modality, to match the training behavior.
VIDEO_MAX_NUM_TILES = 1
IMAGE_PLACEHOLDER = "<image>"
VIDEO_PLACEHOLDER = "<video>"
AUDIO_PLACEHOLDER = "<so_embedding>"


def _resolve_video_context_token_id(config: transformers.PretrainedConfig) -> int:
    """Resolve the internal marker replaced by image tokens during EVS merge."""
    token_id = getattr(config, "video_context_token_id", None)
    # Tokenizer IDs are nonnegative. This marker stays in evs_ids and is
    # replaced before token embedding, so it needs no vocabulary entry.
    return -1 if token_id is None else token_id


def _compute_aspect_preserving_size(
    orig_w: int,
    orig_h: int,
    target_num_patches: int,
    patch_size: int,
    downsample_ratio: float,
) -> Tuple[int, int]:
    """Compute target pixel dimensions preserving aspect ratio.

    Mirrors Megatron-LM / vLLM video frame resizing: target area in patch-grid
    space is *target_num_patches*, distributed according to the source aspect
    ratio, then snapped to a multiple of the required divisor (2 for pixel-shuffle).

    Returns:
        (target_w, target_h) in pixels.
    """
    aspect_wh = orig_w / max(orig_h, 1)
    ph = round(math.sqrt(target_num_patches / aspect_wh))
    pw = round(math.sqrt(target_num_patches * aspect_wh))
    ph = max(ph, 1)
    pw = max(pw, 1)

    reduction_factor = int(round(1 / downsample_ratio))
    required_divisor = reduction_factor
    if required_divisor > 1:
        rem_h = ph % required_divisor
        rem_w = pw % required_divisor
        ph_up = ph + (required_divisor - rem_h if rem_h else 0)
        ph_down = ph - rem_h
        pw_up = pw + (required_divisor - rem_w if rem_w else 0)
        pw_down = pw - rem_w
        if ph_up * pw_up <= target_num_patches:
            ph, pw = ph_up, pw_up
        else:
            ph = max(required_divisor, ph_down)
            pw = max(required_divisor, pw_down)

    return pw * patch_size, ph * patch_size  # (width, height) in pixels


def get_video_target_size_and_feature_size(
    orig_w: int,
    orig_h: int,
    target_patches: int,
    maintain_aspect_ratio: bool,
    patch_size: int,
    downsample_ratio: float,
) -> Tuple[int, int, int]:
    """Compute target (width, height) and feature_size for video resize.

    Returns:
        (target_w, target_h, feature_size) where feature_size is the
        post-pixel-shuffle token count per frame.
    """
    if maintain_aspect_ratio:
        target_w, target_h = _compute_aspect_preserving_size(
            orig_w=orig_w,
            orig_h=orig_h,
            target_num_patches=target_patches,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
        )
    else:
        reduction_factor = int(round(1 / downsample_ratio))
        side = int(math.sqrt(target_patches))
        side = max(reduction_factor, (side // reduction_factor) * reduction_factor)
        target_w = side * patch_size
        target_h = side * patch_size

    feature_size = int((target_h // patch_size) * downsample_ratio) * int(
        (target_w // patch_size) * downsample_ratio
    )
    return target_w, target_h, feature_size


def _media_to_raw_chw(media: Union[Image.Image, torch.Tensor]) -> torch.Tensor:
    """Convert a single PIL Image or [0,1] tensor to a CHW float tensor in [0, 255]."""
    if isinstance(media, Image.Image):
        return _pil_to_chw_tensor(media)
    if isinstance(media, torch.Tensor):
        return media * 255.0
    raise TypeError(f"Unsupported media type: {type(media)}")


def _video_frames_to_raw_tensor(
    video_frames: List[Union[Image.Image, torch.Tensor]],
) -> torch.Tensor:
    """Convert video frames (PIL or tensor) to a stacked [N, 3, H, W] float tensor in [0, 255]."""
    return torch.stack([_media_to_raw_chw(f) for f in video_frames])


def video_to_pixel_values(
    video_frames: List[Union[Image.Image, torch.Tensor]],
    *,
    input_size: int,
    video_target_num_patches: Optional[int] = None,
    video_maintain_aspect_ratio: bool = False,
    patch_size: int = 16,
    downsample_ratio: float = 0.5,
    norm_mean: Optional[torch.Tensor] = None,
    norm_std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convert video frames (PIL Images or tensors) to a normalized pixel-value tensor.

    Resizes via bicubic interpolation, clamps overshoot, rescales to [0, 1],
    then applies mean/std normalization.

    Returns:
        Tensor of shape [num_frames, 3, H, W].
    """
    video_tensor = _video_frames_to_raw_tensor(video_frames)

    if video_target_num_patches is not None:
        target_w, target_h, _ = get_video_target_size_and_feature_size(
            orig_w=video_tensor.shape[3],
            orig_h=video_tensor.shape[2],
            target_patches=video_target_num_patches,
            maintain_aspect_ratio=video_maintain_aspect_ratio,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
        )
    else:
        target_h, target_w = input_size, input_size

    if norm_mean is not None and norm_std is not None:
        norm_mean = norm_mean.to(video_tensor.device)
        norm_std = norm_std.to(video_tensor.device)
    return _resize_and_normalize(video_tensor, target_h, target_w, norm_mean, norm_std)


def _get_media_dimensions(media: Image.Image | torch.Tensor | np.ndarray) -> Tuple[int, int]:
    """Return (width, height) for a PIL image, CHW tensor or decoded HWC frame."""
    if isinstance(media, np.ndarray):
        return media.shape[1], media.shape[0]
    if isinstance(media, torch.Tensor):
        return media.shape[2], media.shape[1]
    return media.width, media.height


def _pil_to_chw_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a CHW float tensor in [0, 255]."""
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float()


def _resize_and_normalize(
    tensor: torch.Tensor,
    target_h: int,
    target_w: int,
    norm_mean: Optional[torch.Tensor] = None,
    norm_std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bicubic resize + rescale to [0, 1] + optional mean/std normalization."""
    needs_unsqueeze = tensor.ndim == 3
    if needs_unsqueeze:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[-2] != target_h or tensor.shape[-1] != target_w:
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    # Clamp bicubic overshoot to valid pixel range and rescale to [0, 1].
    tensor = tensor.clamp(0, 255).div_(255.0)
    if norm_mean is not None and norm_std is not None:
        tensor = tensor.sub_(norm_mean).div_(norm_std)
    if needs_unsqueeze:
        tensor = tensor.squeeze(0)
    return tensor


@dataclass
class DynamicResolutionParams:
    media: Union[Image.Image, torch.Tensor]
    num_tiles: int
    num_embeddings: int
    patch_size: Tuple[int, int]  # (width_patches, height_patches)


def _get_vision_encoder_cuda_graph_config(
    mm_config: Optional["MultimodalConfig"],
) -> Optional["MultimodalEncoderCudaGraphConfig"]:
    """Select the vision tower's graph config from the model-wide modality mapping."""
    if mm_config is None or mm_config.encoder_cuda_graph is None:
        return None
    return mm_config.encoder_cuda_graph.get("vision")


class DynamicResolutionImageTiler:
    """Adaptive image sizing for dynamic resolution encoding.

    Instead of the InternVL-style fixed-tile approach, dynamic resolution
    scales each image to a target size based on a token budget, preserving
    aspect ratio and using pixel shuffle for downsampling.
    """

    def __init__(
        self,
        *,
        max_model_len: int,
        patch_size: int,
        min_num_patches: int,
        max_num_patches: int,
        downsample_ratio: float,
        norm_mean: Sequence[float],
        norm_std: Sequence[float],
        factor_max: float = 1.0,
    ) -> None:
        self._patch_size = patch_size
        self._max_model_len = max_model_len
        self._min_num_patches = min_num_patches
        self._max_num_patches = max_num_patches if max_num_patches > 0 else float("inf")
        self._factor_max = factor_max
        self.norm_mean = torch.tensor(norm_mean).reshape(3, 1, 1)
        self.norm_std = torch.tensor(norm_std).reshape(3, 1, 1)
        # For pixel_shuffle with downsample_ratio=0.5, each 2x2 patch grid -> 1 token
        if downsample_ratio >= 1:
            raise ValueError(f"downsample_ratio must be < 1, got {downsample_ratio}.")
        reduction_factor = 1 / downsample_ratio
        if reduction_factor != 2.0:
            raise ValueError(
                "Only a reduction factor of 2.0 is supported (downsample_ratio=0.5), "
                f"got {reduction_factor} ({downsample_ratio=})."
            )
        self._reduction_factor = int(reduction_factor)

    @property
    def patch_pixel_size(self) -> int:
        """Pixel size of one patch."""
        return self._patch_size

    def _get_num_embeddings(self, width: int, height: int) -> int:
        """Post pixel-shuffle token count."""
        num_patches = width * height
        return num_patches // (self._reduction_factor**2)

    def max_num_tokens_available(self, text_prompt_length: int) -> int:
        # The -4 is to account for BOS, EOS, and image start / end tokens.
        # TODO: investigate whether this should take the number of images into account.
        return self._max_model_len - text_prompt_length - 4

    def process_media(
        self, media: Union[Image.Image, torch.Tensor], num_tokens_available: int
    ) -> Tuple[DynamicResolutionParams, int]:
        """Process a single media item and return its parameters.

        Args:
            media: The media item to process (PIL Image or CHW tensor).
            num_tokens_available: Number of tokens available for this media.

        Returns:
            DynamicResolutionParams for the media, and the token count.
        """
        orig_width, orig_height = _get_media_dimensions(media)
        closest_patch_height = round(orig_height / self._patch_size + 0.5)
        closest_patch_width = round(orig_width / self._patch_size + 0.5)
        patches = closest_patch_height * closest_patch_width

        factor = min(math.sqrt(num_tokens_available / patches), self._factor_max)
        target_patch_height = math.floor(factor * closest_patch_height)
        target_patch_width = math.floor(factor * closest_patch_width)

        # Enforce min_num_patches.
        if (
            num_tokens_available > self._min_num_patches
            and target_patch_height * target_patch_width < self._min_num_patches
        ):
            up_factor = math.sqrt(
                self._min_num_patches / (target_patch_height * target_patch_width)
            )
            target_patch_height = math.ceil(up_factor * target_patch_height)
            target_patch_width = math.ceil(up_factor * target_patch_width)

        # Round patch grid to be divisible by 2 for pixel shuffle.
        required_divisor = 2
        rem_h = target_patch_height % required_divisor
        if rem_h != 0:
            inc_h = required_divisor - rem_h
            if (target_patch_height + inc_h) * target_patch_width <= num_tokens_available:
                target_patch_height += inc_h
            else:
                target_patch_height = max(required_divisor, target_patch_height - rem_h)

        rem_w = target_patch_width % required_divisor
        if rem_w != 0:
            inc_w = required_divisor - rem_w
            if target_patch_height * (target_patch_width + inc_w) <= num_tokens_available:
                target_patch_width += inc_w
            else:
                target_patch_width = max(required_divisor, target_patch_width - rem_w)

        num_embeddings = self._get_num_embeddings(target_patch_width, target_patch_height)
        token_count = target_patch_width * target_patch_height

        return DynamicResolutionParams(
            media=media,
            num_tiles=1,
            num_embeddings=num_embeddings,
            patch_size=(target_patch_width, target_patch_height),
        ), token_count

    def compute_params(
        self, media_list: List[Union[Image.Image, torch.Tensor]], num_tokens_available: int
    ) -> List[DynamicResolutionParams]:
        """Compute parameters for all images with iterative token budgeting."""
        # Scale up by pixel shuffle factor (2^2 = 4)
        num_tokens_available = num_tokens_available * (self._reduction_factor**2)
        num_tokens_available = max(num_tokens_available, self._min_num_patches * len(media_list))

        num_tokens_per_media = [
            max(min(num_tokens_available, self._max_num_patches), self._min_num_patches)
        ] * len(media_list)

        # This loop keeps scaling down the number of tokens for each element in `num_tokens_per_media`
        # by the same amount until the sum of the token counts across all elements fits within the
        # `num_tokens_available` budget. The cap at 10 is to ensure the loop terminates, since the
        # `process_media` method applies rounding in such a way that could lead to the token count
        # (slightly) exceeding the prior iteration's downscaling.
        for _ in range(10):
            params = []
            token_counts = []

            for media, tokens_for_media in zip(media_list, num_tokens_per_media):
                param, token_count = self.process_media(media, tokens_for_media)
                params.append(param)
                token_counts.append(token_count)

            total_tokens = sum(token_counts)
            if total_tokens <= num_tokens_available:
                return params

            # Over budget - scale down proportionally.
            scaling_factor = num_tokens_available / total_tokens
            scaled = [max(self._min_num_patches, int(tc * scaling_factor)) for tc in token_counts]
            if any(s < o for s, o in zip(scaled, num_tokens_per_media)):
                num_tokens_per_media = scaled
            else:
                num_tokens_per_media = [self._min_num_patches] * len(media_list)

        raise ValueError("Token budget iteration failed to converge")

    @staticmethod
    def stack(images: List[torch.Tensor], patch_size: int) -> torch.Tensor:
        """Rearrange images into patches and concatenate."""
        imgs = [_rearrange_img(img, patch_size) for img in images]
        return torch.cat(imgs, dim=0).unsqueeze(0)


# Make this a runtime lookup rather than a module-wide constant for easier unit testing.
class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.pow(torch.nn.functional.relu(x), 2)


_RADIO_BLOCKS = "vision_model.radio_model.model.blocks."
_RADIO_PATCH_GEN = "vision_model.radio_model.model.patch_generator."

# ModelOpt names tensors after the module attribute path; ``RADIOVisionModel``
# loads the release checkpoint's hand-built layout. This table maps one onto the
# other.
_MODELOPT_VISION_RENAMES = {
    "vision_projector.vision_final_layernorm.weight": "vision_final_layernorm.weight",
    "vision_projector.vision_final_layernorm.bias": "vision_final_layernorm.bias",
    "vision_projector.mlp1.norm.weight": "mlp1.0.weight",
    "vision_projector.mlp1.linear1.weight": "mlp1.1.weight",
    # Index 2 of the mlp1 Sequential is SquaredReLU, which has no parameters.
    "vision_projector.mlp1.linear2.weight": "mlp1.3.weight",
    "vision_model.embeddings.patch_projection.weight": _RADIO_PATCH_GEN + "embedder.weight",
    "vision_model.embeddings.video_patch_projection.weight": (
        _RADIO_PATCH_GEN + "video_embedder.weight"
    ),
    "vision_model.embeddings.position_embedding": _RADIO_PATCH_GEN + "pos_embed",
    "vision_model.embeddings.cls_register_token": _RADIO_PATCH_GEN + "cls_token.token",
}

# Per-block leaf renames. ``mlp.fc{1,2}`` and ``norm{1,2}`` already agree.
_MODELOPT_BLOCK_RENAMES = {
    "attention.output.dense": "attn.proj",
    "mlp.fc1": "mlp.fc1",
    "mlp.fc2": "mlp.fc2",
    "norm1": "norm1",
    "norm2": "norm2",
}

_MODELOPT_QKV_PARTS = {"query": 0, "key": 1, "value": 2}
_MODELOPT_FUSION_ORDER = sorted(_MODELOPT_QKV_PARTS, key=_MODELOPT_QKV_PARTS.get)

_MODELOPT_BLOCK_RE = re.compile(r"^vision_model\.encoder\.layer\.(\d+)\.(.+)$")


def _normalize_vision_weights(weights: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return the vision subset of ``weights`` in the BF16 release's key spelling.

    A no-op for release-format checkpoints; ModelOpt ones get their encoder,
    embeddings and projector namespaces rewritten and their Q/K/V re-fused. The
    result aliases ``weights``, which still holds every tensor, so a caller
    freeing by prefix must free ``vision_projector`` as well as ``mlp1``.
    """
    # The two layouts share no key, so any ModelOpt spelling present identifies
    # the format. Probing the rename table keeps the check and the mapping it
    # selects from drifting apart.
    is_modelopt = any(key in weights for key in _MODELOPT_VISION_RENAMES)
    if not is_modelopt:
        return {
            k: v
            for k, v in weights.items()
            if k.startswith(("mlp1.", "vision_model.", "vision_final_layernorm."))
        }

    remapped: Dict[str, torch.Tensor] = {}
    # layer index -> part ("query"/"key"/"value") -> suffix -> tensor
    qkv_parts: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}

    for key, value in weights.items():
        if key in _MODELOPT_VISION_RENAMES:
            remapped[_MODELOPT_VISION_RENAMES[key]] = value
            continue
        if not key.startswith(("vision_model.", "vision_projector.")):
            continue
        # Summary-token indices are derived at runtime, not loaded.
        if key == "vision_model.summary_idxs":
            continue

        match = _MODELOPT_BLOCK_RE.match(key)
        if match is None:
            raise ValueError(
                f"Unrecognized vision weight in ModelOpt-exported checkpoint: {key}. "
                "The vision key layout changed; extend _MODELOPT_VISION_RENAMES."
            )
        layer, rest = match.group(1), match.group(2)

        # There is no LayerScale module to load these into, so dropping them is
        # only sound while they are the identity.
        if rest in ("layer_scale1.lambda1", "layer_scale2.lambda1"):
            if not torch.allclose(value.float(), torch.ones_like(value, dtype=torch.float32)):
                raise ValueError(
                    f"{key} is not all-ones, so LayerScale is not the identity for this "
                    "checkpoint. The RADIO port has no LayerScale and would silently drop it."
                )
            continue

        leaf, _, suffix = rest.rpartition(".")
        qkv_match = re.match(r"^attention\.attention\.(query|key|value)$", leaf)
        if qkv_match is not None:
            part = qkv_match.group(1)
            qkv_parts.setdefault(layer, {}).setdefault(part, {})[suffix] = value
            continue

        renamed_leaf = _MODELOPT_BLOCK_RENAMES.get(leaf)
        if renamed_leaf is None:
            raise ValueError(
                f"Unrecognized vision block weight in ModelOpt-exported checkpoint: {key}. "
                "Extend _MODELOPT_BLOCK_RENAMES."
            )
        remapped[f"{_RADIO_BLOCKS}{layer}.{renamed_leaf}.{suffix}"] = value

    # Fuse in the order ``split_fused_qkv`` splits them back apart.
    for layer, parts in qkv_parts.items():
        missing = set(_MODELOPT_QKV_PARTS) - set(parts)
        if missing:
            raise ValueError(
                f"vision encoder layer {layer} is missing {sorted(missing)} of the Q/K/V "
                "projections; cannot re-fuse the attention weights."
            )
        # Only weights and biases can be concatenated row-wise, and all three
        # parts must carry the same set. Anything else -- a per-tensor scale, or
        # a bias on q but not k -- would fuse into a silently wrong tensor.
        suffixes = set(parts["query"])
        for part in ("key", "value"):
            if set(parts[part]) != suffixes:
                raise ValueError(
                    f"vision encoder layer {layer}: {part} carries {sorted(parts[part])} "
                    f"but query carries {sorted(suffixes)}; cannot re-fuse the "
                    "attention weights."
                )
        unfusable = suffixes - {"weight", "bias"}
        if unfusable:
            raise ValueError(
                f"vision encoder layer {layer} attaches {sorted(unfusable)} to its Q/K/V "
                "projections. Row-wise concatenation is only correct for weights and "
                "biases; extend this branch before loading such a checkpoint."
            )
        for suffix in sorted(suffixes):
            tensors = [parts[p][suffix] for p in _MODELOPT_FUSION_ORDER]
            remapped[f"{_RADIO_BLOCKS}{layer}.attn.qkv.{suffix}"] = torch.cat(tensors, dim=0)

    return remapped


# Source codes are from NemotronH_Nano_VL_V2 modeling.py.
class NemotronHVisionEncoder(transformers.PreTrainedModel):
    _supports_flash_attn = True

    def __init__(self, model_config: ModelConfig[transformers.PretrainedConfig]):
        config = model_config.pretrained_config
        super().__init__(config)
        self.model_config = model_config
        self.image_size = config.force_image_size
        self.patch_size = config.patch_size
        self.num_image_token = int(
            (self.image_size // self.patch_size) ** 2 * (config.downsample_ratio**2)
        )
        self.downsample_ratio = config.downsample_ratio
        self.spatial_merge_size = int(self.patch_size / self.downsample_ratio)
        # Pixel shuffle version.
        self.ps_version = config.ps_version
        if self.ps_version not in (supported_versions := {"v1", "v2"}):
            raise NotImplementedError(
                f"Unsupported {config.ps_version=}. Supported versions: {supported_versions}."
            )
        # Use config value if explicitly set (EVS enabled), otherwise default to 0.0 (EVS disabled)
        self.video_pruning_rate = (
            model_config.video_pruning_rate if model_config.video_pruning_rate is not None else 0.0
        )
        if hasattr(config, "norm_mean") and config.norm_mean is not None:
            self.register_buffer(
                "norm_mean", torch.tensor(config.norm_mean).reshape(3, 1, 1), persistent=False
            )
            self.register_buffer(
                "norm_std", torch.tensor(config.norm_std).reshape(3, 1, 1), persistent=False
            )
        else:
            self.norm_mean = None
            self.norm_std = None

        # Temporal compression config (for video).
        vision_config = config.vision_config if hasattr(config, "vision_config") else config
        self.video_temporal_patch_size = getattr(vision_config, "video_temporal_patch_size", 1)
        vision_ln_eps = getattr(vision_config, "layer_norm_eps", None)
        self._vision_final_layernorm_eps = 1e-6 if vision_ln_eps is None else vision_ln_eps
        self.vision_final_layernorm: Optional[nn.LayerNorm] = None

        # Construct the vision projection.
        self.vit_hidden_size = config.vit_hidden_size
        self.vision_projection_hidden_size = config.projector_hidden_size
        self.llm_hidden_size = config.llm_config.hidden_size

        # Different versions of the configuration code may have a different name for the same value.
        eps = getattr(config.llm_config, "rms_norm_eps", None)
        if eps is None:
            eps = config.llm_config.layer_norm_epsilon

        self.mlp1 = nn.Sequential(
            nn.RMSNorm(
                self.vit_hidden_size * int(1 / self.downsample_ratio) ** 2,
                eps=eps,
                dtype=config.torch_dtype,
            ),
            nn.Linear(
                self.vit_hidden_size * int(1 / self.downsample_ratio) ** 2,
                self.vision_projection_hidden_size,
                bias=False,
                dtype=config.torch_dtype,
            ),
            SquaredReLU(),
            nn.Linear(
                self.vision_projection_hidden_size,
                self.llm_hidden_size,
                bias=False,
                dtype=config.torch_dtype,
            ),
        )

        # Construct the vision encoder.
        vision_model_config = copy.deepcopy(model_config)
        vision_model_config.pretrained_config = vision_model_config.pretrained_config.vision_config
        mm_config = model_config.multimodal_config
        encoder_cuda_graph_config = _get_vision_encoder_cuda_graph_config(mm_config)
        self.vision_model = RADIOVisionModel(
            vision_model_config,
            disable_quantization=True,
            vision_attn_backend=model_config.get_encoder_attention_backend("vision", "FLASHINFER"),
            encoder_cuda_graph_config=encoder_cuda_graph_config,
        )

    def load_weights(self, weights):
        weights = _normalize_vision_weights(weights)

        # Load optional vision_final_layernorm weights (present on MTP ModelOpt checkpoints).
        vision_final_ln_weights = {
            k.removeprefix("vision_final_layernorm."): v
            for k, v in weights.items()
            if k.startswith("vision_final_layernorm.")
        }
        if vision_final_ln_weights:
            ref_param = self.mlp1[0].weight
            self.vision_final_layernorm = nn.LayerNorm(
                self.vit_hidden_size,
                eps=self._vision_final_layernorm_eps,
                device=ref_param.device,
                dtype=ref_param.dtype,
            )
            self.vision_final_layernorm.train(self.training)
            self.vision_final_layernorm.load_state_dict(vision_final_ln_weights, strict=True)
        else:
            self.vision_final_layernorm = None

        # Load mlp1 weights.
        mlp1_weights = {
            k.replace("mlp1.", ""): v for k, v in weights.items() if k.startswith("mlp1.")
        }
        self.mlp1.load_state_dict(mlp1_weights, strict=True)

        # Load vision encoder weights.
        vision_encoder_weights = {
            k.replace("vision_model.", ""): v
            for k, v in weights.items()
            if k.startswith("vision_model.")
        }
        self.vision_model.load_weights(vision_encoder_weights)

    def enable_radio_cuda_graph(self) -> None:
        """Enable CUDA graph replay for RADIO transformer blocks."""
        self.vision_model.enable_blocks_cuda_graph()

    @torch.compile
    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(
            n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor))
        )
        if self.ps_version == "v1":
            logger.warning(
                "In ps_version 'v1', the height and width have not been swapped back, "
                "which results in a transposed image."
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values, num_frames=None):
        """Extract vision features, optionally with temporal compression.

        Args:
            pixel_values: [N, 3, H, W] tensor of frames/images.
            num_frames: When provided and video_temporal_patch_size > 1,
                enables temporal compression (tubelet embedding).
        """
        # When temporal compression is active, align micro-batch boundaries
        # to multiples of T so chunk splits don't break tubelets.
        T = self.video_temporal_patch_size if num_frames is not None else 1
        micro_batch_size = 128 - (128 % T) if T > 1 else 128

        n = pixel_values.shape[0]
        H_patches = pixel_values.shape[2] // self.patch_size
        W_patches = pixel_values.shape[3] // self.patch_size

        vit_embeds_lst = []
        for i in range(0, n, micro_batch_size):
            micro_batch_pixel_values = pixel_values[i : i + micro_batch_size]
            if num_frames is not None and T > 1:
                vit_embeds = self.vision_model(
                    micro_batch_pixel_values, num_frames=micro_batch_pixel_values.shape[0]
                )
            else:
                vit_embeds = self.vision_model(micro_batch_pixel_values)
            if self.vision_final_layernorm is not None:
                vit_embeds = self.vision_final_layernorm(vit_embeds)
            # Down-sampling and projection.
            vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], H_patches, W_patches, -1)
            vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
            vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
            vit_embeds = self.mlp1(vit_embeds)
            vit_embeds_lst.append(vit_embeds)
        vit_embeds = torch.cat(vit_embeds_lst, dim=0)
        return vit_embeds

    def pixel_shuffle_dynamic_res(
        self, x: torch.Tensor, image_sizes: List[Tuple[int, int]]
    ) -> torch.Tensor:
        """Pixel shuffle for variable-size images in a concatenated sequence."""
        scale_factor = self.downsample_ratio
        patch_dim = self.patch_size
        seq_lens = calc_seq_lens(image_sizes, patch_dim)
        splits = torch.split(x, seq_lens, dim=1)
        out = []
        for i, sv in enumerate(splits):
            h = image_sizes[i][0] // patch_dim
            w = image_sizes[i][1] // patch_dim
            sv = sv.reshape(sv.shape[0], h, w, -1)

            n, h_dim, w_dim, c = sv.size()
            sv = sv.view(n, h_dim, int(w_dim * scale_factor), int(c / scale_factor))
            sv = sv.permute(0, 2, 1, 3).contiguous()
            sv = sv.view(
                n,
                int(w_dim * scale_factor),
                int(h_dim * scale_factor),
                int(c / (scale_factor * scale_factor)),
            )

            # NOTE: the input processor explicitly checks that dynamic resolution is always used
            # with `ps_version="v2"`..
            if self.ps_version != "v2":
                raise RuntimeError("Dynamic resolution requires pixel shuffling version 'v2'.")
            sv = sv.permute(0, 2, 1, 3).contiguous()

            sv = sv.reshape(sv.shape[0], -1, sv.shape[-1])
            out.append(sv)

        return torch.cat(out, dim=1)

    def _preprocess_raw_images(
        self,
        raw_pixel_values: List[torch.Tensor],
        image_sizes: List[Tuple[int, int]],
    ) -> torch.Tensor:
        """Resize, normalize, and rearrange raw images into patch format."""
        target_dtype = self.mlp1[1].weight.dtype
        processed = []
        for raw_tensor, (tgt_h, tgt_w) in zip(raw_pixel_values, image_sizes, strict=True):
            processed.append(
                _resize_and_normalize(raw_tensor, tgt_h, tgt_w, self.norm_mean, self.norm_std)
            )

        return DynamicResolutionImageTiler.stack(processed, self.patch_size).to(target_dtype)

    def extract_feature_dynamic(
        self, pixel_values_flat: torch.Tensor, image_sizes: List[Tuple[int, int]]
    ) -> torch.Tensor:
        """Dynamic resolution feature extraction for variable-size images."""
        vit_embeds = self.vision_model(pixel_values_flat, image_sizes=image_sizes)
        if self.vision_final_layernorm is not None:
            vit_embeds = self.vision_final_layernorm(vit_embeds)
        vit_embeds = self.pixel_shuffle_dynamic_res(vit_embeds, image_sizes=image_sizes)
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    def apply_evs_per_video(
        self, mm_embed: torch.Tensor, video_sizes: List[Tuple]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply EVS to the multimodal embedding for a single video.

        mm_embed may be 2D [total_tokens, hidden] (mixed aspect ratios) or
        3D [total_tiles, spatial_tokens, hidden] (uniform aspect ratios).
        """
        is_2d = mm_embed.dim() == 2
        hidden_size = mm_embed.shape[-1]
        T = self.video_temporal_patch_size
        start_idx, mm_embed_list, num_tokens_per_video = 0, [], []
        for video_size in video_sizes:
            # Fetch mm_embed correctly for the flattened temporal/patches dimension.
            t, p, ih, iw = video_size
            num_tubelets, wh = self._video_tubelet_geometry(t, T, ih, iw)

            if is_2d:
                total_tokens = num_tubelets * p * wh
                partial_mm_embed = mm_embed[start_idx : start_idx + total_tokens]
                partial_mm_embed = partial_mm_embed.reshape(num_tubelets * p, wh, hidden_size)
                start_idx += total_tokens
            else:
                partial_mm_embed = mm_embed[start_idx : start_idx + num_tubelets * p]
                # -> [num_tubelets * num_patches_per_frame, h*w, hidden_size]
                start_idx += num_tubelets * p

            # Need to expose temporal dimension for EVS.
            reshaped_partial_mm_embed = partial_mm_embed.reshape(
                num_tubelets, p, wh, hidden_size
            ).reshape(num_tubelets, p * wh, hidden_size)
            # -> [num_tubelets, num_patches_per_frame*h*w, hidden_size]

            original_retention_mask = compute_retention_mask(
                video_embeds=reshaped_partial_mm_embed,
                video_size=(num_tubelets, p * ih, iw),
                spatial_merge_size=self.spatial_merge_size,
                pruning_ratio=self.video_pruning_rate,
                flatten_output=False,
            ).flatten(start_dim=1)
            # -> [num_tubelets, num_patches_per_frame*h*w]
            num_tokens_per_frame = original_retention_mask.sum(dim=1)
            retention_mask = original_retention_mask.reshape(num_tubelets, p, wh).reshape(
                num_tubelets * p, wh
            )
            # -> [num_tubelets * num_patches_per_frame, h*w]

            partial_mm_embed = partial_mm_embed[retention_mask]
            mm_embed_list.append(partial_mm_embed)
            num_tokens_per_video.append(num_tokens_per_frame)
        mm_embed = torch.cat(mm_embed_list, dim=0)
        num_tokens_in_video = torch.cat(num_tokens_per_video, dim=0)
        return mm_embed, num_tokens_in_video

    def apply_evs(
        self, mm_embedding: List[torch.Tensor], multimodal_data_lst: List[Dict[str, Any]]
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor | None]]]:
        """Apply EVS to the multimodal embedding."""
        # Skip EVS if pruning ratio is 0.
        if self.video_pruning_rate <= 0:
            return mm_embedding, None

        video_sizes_list = [
            (mm_data.get("video") or {}).get("video_size") for mm_data in multimodal_data_lst
        ]
        if not any(video_sizes_list):
            return mm_embedding, None

        mm_embedding_evs = []
        num_tokens_in_videos = []
        for mm_embed, video_sizes in zip(mm_embedding, video_sizes_list):
            if video_sizes is None:
                mm_embedding_evs.append(mm_embed)
                num_tokens_in_videos.append(None)
            else:
                mm_embed, num_tokens_per_frames = self.apply_evs_per_video(mm_embed, video_sizes)
                mm_embedding_evs.append(mm_embed)
                num_tokens_in_videos.append(num_tokens_per_frames)
        return mm_embedding_evs, num_tokens_in_videos

    def forward(
        self, multimodal_params: List[MultimodalParams]
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor | None]]]:
        # Group each param into one of three encoder sub-paths and call
        # each encoder once over its bucket. RADIO's temporal path packs
        # each tubelet as its own attention sequence, so cross-request
        # video batching is safe as long as videos in the same group
        # share frame shape and tubelet alignment (handled in
        # `_encode_temporal_video`).
        multimodal_data_list = [p.multimodal_data for p in multimodal_params]
        buckets: Dict[str, List[Dict[str, Any]]] = {
            "dynamic_image": [],
            "fixed_tile": [],
            "video_temporal": [],
        }
        plan: List[str] = []
        for multimodal_data in multimodal_data_list:
            # This encoder emits one row per param, so a mixed image+video
            # param has no place to route. `_encode_vision` (mixin path)
            # splits mixed params into virtual per-modality params before
            # calling here.
            image_data = multimodal_data.get("image")
            video_data = multimodal_data.get("video")
            if (image_data is not None) == (video_data is not None):
                raise ValueError(
                    "NemotronHVisionEncoder expects exactly one of image / video "
                    f"per param, got image={image_data is not None}, video={video_data is not None}."
                )
            if image_data is not None:
                data = image_data
                modality = "dynamic_image" if "image_sizes" in data else "fixed_tile"
            else:
                data = video_data
                # T==1 video with tensor pixel_values shape-matches a fixed tile.
                modality = (
                    "video_temporal"
                    if self.video_temporal_patch_size > 1 or isinstance(data["pixel_values"], list)
                    else "fixed_tile"
                )
            plan.append(modality)
            buckets[modality].append(data)

        outputs_by_modality: Dict[str, List[torch.Tensor]] = {
            "dynamic_image": self._encode_dynamic_image(buckets["dynamic_image"]),
            "fixed_tile": self._encode_fixed_tile(buckets["fixed_tile"]),
            "video_temporal": self._encode_temporal_video(buckets["video_temporal"]),
        }
        # Reassemble in input order. Each modality's output list is in
        # input-param order (helpers preserve it), so an independent
        # cursor per modality suffices.
        cursor_by_modality = {modality: 0 for modality in outputs_by_modality}
        mm_embedding: List[torch.Tensor] = []
        for modality in plan:
            mm_embedding.append(outputs_by_modality[modality][cursor_by_modality[modality]])
            cursor_by_modality[modality] += 1

        mm_embedding, num_tokens_in_videos = self.apply_evs(mm_embedding, multimodal_data_list)
        mm_embedding = [embed.reshape(-1, self.llm_hidden_size) for embed in mm_embedding]
        return mm_embedding, num_tokens_in_videos

    def _encode_dynamic_image(self, image_data_list: List[Dict[str, Any]]) -> List[torch.Tensor]:
        """Encode all dynamic-resolution image requests in a single ViT forward.

        Returns one 3-D embedding tensor per request, in input order.
        """
        if not image_data_list:
            return []

        raw_pixel_values: List[torch.Tensor] = []
        image_sizes: List[Tuple[int, int]] = []
        images_per_request: List[int] = []
        for data in image_data_list:
            raw_pixel_values.extend(data["pixel_values"])
            image_sizes.extend(data["image_sizes"])
            images_per_request.append(len(data["image_sizes"]))

        if self.norm_mean is not None:
            pixel_values_flat = self._preprocess_raw_images(raw_pixel_values, image_sizes)
        elif len(raw_pixel_values) == 1:
            pixel_values_flat = raw_pixel_values[0]
        else:
            pixel_values_flat = torch.cat(raw_pixel_values, dim=0)

        # `extract_feature_dynamic` concatenates per-image embeddings along
        # dim=1, so we split by cumulative per-request post-shuffle token count.
        batched_embeds = self.extract_feature_dynamic(pixel_values_flat, image_sizes)
        scale_squared = self.downsample_ratio**2
        per_image_token_counts = [
            round(seq_len * scale_squared)
            for seq_len in calc_seq_lens(image_sizes, self.patch_size)
        ]
        per_request_token_counts: List[int] = []
        cursor = 0
        for n_images in images_per_request:
            per_request_token_counts.append(sum(per_image_token_counts[cursor : cursor + n_images]))
            cursor += n_images
        return list(torch.split(batched_embeds, per_request_token_counts, dim=1))

    def _encode_fixed_tile(self, data_list: List[Dict[str, Any]]) -> List[torch.Tensor]:
        """Encode all fixed-tile requests (images + T==1 videos) in a single ViT forward.

        Returns one 3-D embedding tensor per request, in input order.
        """
        if not data_list:
            return []
        pixel_values = torch.cat([data["pixel_values"] for data in data_list], dim=0)
        patches_per_request = [data["pixel_values"].shape[0] for data in data_list]
        batched_embeds = self.extract_feature(pixel_values)
        return list(torch.split(batched_embeds, patches_per_request, dim=0))

    def _encode_temporal_video(self, video_data_list: List[Dict[str, Any]]) -> List[torch.Tensor]:
        """Encode all temporal video requests, batching same-shape videos in one ViT pass.

        Each video contributes ``t * num_tiles_per_frame`` input tiles. Videos that
        share ``(frame H, frame W, num_tiles_per_frame, dtype)`` and have an input
        tile count divisible by ``T`` are concatenated and run through a single
        ``extract_feature`` call. RADIO packs each tubelet as its own attention
        sequence, so cross-video tubelets cannot attend to one another. Misaligned
        videos (``t * p`` not divisible by ``T``) fall back to a per-video call so
        ``forward_video``'s implicit end-padding stays self-contained.

        Returns one per-request 2-D tensor (in ``video_data_list`` order).
        Each per-video block has shape ``[num_tubelets * spatial_tokens, hidden]``,
        matching what ``apply_evs_per_video`` slices and reshapes downstream.
        """
        if not video_data_list:
            return []

        T = self.video_temporal_patch_size

        # Walk all videos across all requests and collect per-video metadata.
        # `entries[i]` is (request_index, video_index_in_request, frames_tensor, t, p).
        entries: List[Tuple[int, int, torch.Tensor, int, int]] = []
        for req_idx, data in enumerate(video_data_list):
            pixel_values = data["pixel_values"]
            video_size_list = data.get("video_size", [])
            per_video = isinstance(pixel_values, list)
            frame_offset = 0
            for vid_idx, video_size in enumerate(video_size_list):
                t = video_size[0]
                p = video_size[1]
                total_tiles = t * p
                if per_video:
                    frames_tensor = pixel_values[vid_idx]
                else:
                    frames_tensor = pixel_values[frame_offset : frame_offset + total_tiles]
                    frame_offset += total_tiles
                entries.append((req_idx, vid_idx, frames_tensor, t, p))

        per_video_outputs: List[Optional[torch.Tensor]] = [None] * len(entries)

        # Misaligned videos (`t * p` not divisible by `T`) fall back to a
        # per-video call so `forward_video`'s end-padding stays inside the
        # video. The remaining videos are grouped by frame shape and dtype.
        aligned_groups: Dict[Tuple, List[int]] = {}
        for i, (_, _, frames_tensor, t, p) in enumerate(entries):
            if T > 1 and (t * p) % T != 0:
                vit_embeds = self.extract_feature(frames_tensor, num_frames=t)
                per_video_outputs[i] = vit_embeds.reshape(-1, vit_embeds.shape[-1])
                continue
            key = (frames_tensor.shape[-2], frames_tensor.shape[-1], p, frames_tensor.dtype)
            aligned_groups.setdefault(key, []).append(i)

        for idxs in aligned_groups.values():
            cat_frames = torch.cat([entries[i][2] for i in idxs], dim=0)
            per_video_tile_counts = [entries[i][2].shape[0] for i in idxs]
            # `num_frames` is a non-None flag enabling the temporal path; the
            # actual per-tubelet grouping uses `T` and the cat tensor's shape.
            vit_embeds = self.extract_feature(cat_frames, num_frames=cat_frames.shape[0])
            per_video_tubelet_counts = [n // T if T > 1 else n for n in per_video_tile_counts]
            chunks = torch.split(vit_embeds, per_video_tubelet_counts, dim=0)
            for i, chunk in zip(idxs, chunks):
                per_video_outputs[i] = chunk.reshape(-1, chunk.shape[-1])

        # Re-aggregate per request. Videos within each request appear in the
        # original `vid_idx` order because `entries` was built that way.
        per_request_outputs: List[List[torch.Tensor]] = [[] for _ in video_data_list]
        for entry, output in zip(entries, per_video_outputs):
            per_request_outputs[entry[0]].append(output)
        return [torch.cat(req_outs, dim=0) for req_outs in per_request_outputs]

    def _video_tubelet_geometry(self, t: int, T: int, ih: int, iw: int) -> Tuple[int, int]:
        """Return `(num_tubelets, wh)` for one video.

        num_tubelets: Temporal token count after tubelet compression (`T` consecutive frames -> 1
            tubelet).
        wh: spatial token count per tile.
        """
        num_tubelets = math.ceil(t / T) if T > 1 else t
        wh = int(ih // self.patch_size * self.downsample_ratio) * int(
            iw // self.patch_size * self.downsample_ratio
        )
        return num_tubelets, wh


class NemotronHMultimodalEncoder(NemotronHVisionEncoder):
    """EPD-only encoder wrapper for image/video handoff.

    The full model path can serve more modalities. This wrapper is only for
    the mm_encoder_only EPD worker. It returns one vision embedding tensor
    for image/video inputs and does not run the audio or video-audio
    interleave logic.
    """

    def __init__(self, model_config: ModelConfig[transformers.PretrainedConfig], *args, **kwargs):
        super().__init__(model_config)

    @staticmethod
    def validate_multimodal_request_data(mm_data: Dict[str, Any]) -> None:
        """Reject audio payloads before the executor schedules the request."""
        if mm_data.get("audio") is not None:
            # EPD encoder-only handoff does not own the audio encoder.
            raise ValueError(
                "NemotronHMultimodalEncoder currently supports image/video inputs, not audio."
            )
        video = mm_data.get("video")
        if isinstance(video, dict) and video.get("audio") is not None:
            # TODO(TRTLLM-13129): Add audio support for encoder handoff.
            raise ValueError(
                "NemotronHMultimodalEncoder does not yet encode audio extracted from video."
            )

    def forward(self, multimodal_params: List[MultimodalParams]) -> List[torch.Tensor]:
        for param in multimodal_params:
            self.validate_multimodal_request_data(param.multimodal_data)

        # One `EncoderGroup` per modality — matches how the parent's
        # forward emits one row block per param and lets the framework
        # do the per-modality reorder in one place.
        def _encoder_fn(multimodal_params, modality):
            views = [
                MultimodalParams(
                    multimodal_data={
                        "modality_type": modality,
                        modality: p.multimodal_data[modality],
                    }
                )
                for p in multimodal_params
            ]
            embeds, retained_counts = super(NemotronHMultimodalEncoder, self).forward(views)
            if retained_counts is not None:
                for param, counts in zip(multimodal_params, retained_counts, strict=True):
                    if counts is None:
                        continue
                    tubelet_lengths = [
                        math.ceil(size[0] / self.video_temporal_patch_size)
                        for size in param.multimodal_data["video"]["video_size"]
                    ]
                    # Per-item counts travel with the embedding they describe.
                    param.multimodal_data["multimodal_embedding_metadata"] = [
                        {"retained_token_counts": item.tolist()}
                        for item in counts.split(tubelet_lengths)
                    ]
            return torch.cat(embeds, dim=0)

        pack = lambda params: {"multimodal_params": params}  # noqa: E731
        return [
            encode_multimodal_by_groups(
                (
                    EncoderGroup(("image",), partial(_encoder_fn, modality="image"), pack),
                    EncoderGroup(("video",), partial(_encoder_fn, modality="video"), pack),
                ),
                multimodal_params,
                self,
            )
        ]


class _NemotronMediaTokenizer(MediaTokenizer):
    _markers = ("<img>", "</img>")
    _media_markers = _markers

    def __init__(self, tokenizer: transformers.PreTrainedTokenizerFast) -> None:
        added = tokenizer.get_added_vocab()
        self._markers += tuple(
            m for m in ("<SPECIAL_11>", "<|im_start|>", "<so_start>", "<so_end>") if m in added
        )
        super().__init__(tokenizer)

    @staticmethod
    def _supports(processor: object) -> bool:
        return type(getattr(processor, "tokenizer", None)) is transformers.PreTrainedTokenizerFast

    @staticmethod
    def _supports_output(tokenizer: transformers.PreTrainedTokenizerFast) -> bool:
        from tokenizers.processors import ByteLevel, TemplateProcessing

        # Unpadded encode disables special tokens. The template must keep the input exactly once.
        post = tokenizer.backend_tokenizer.post_processor
        if isinstance(post, TemplateProcessing):
            single = json.loads(post.__getstate__())["single"]
            return [s["Sequence"]["id"] for s in single if "Sequence" in s] == ["A"]
        return post is None or isinstance(post, ByteLevel)

    def _try_encode(self, prompt: str, kwargs: dict[str, Any]) -> None:
        # This processor uses encode() directly. Forward all batched calls.
        return None

    def encode(self, /, *args: Any, **kwargs: Any) -> Any:
        if (
            len(args) == 1
            and type(args[0]) is str
            and len(args[0]) >= self._min_chars
            and kwargs.get("add_special_tokens") is False
            and type(kwargs.get("return_tensors")) is str
            and kwargs["return_tensors"] == "pt"
            and len(kwargs) == 2
            and ("<img>" in args[0] or "<so_start>" in args[0])
        ):
            ids = self._cache.encode(self._plain, args[0])
            return transformers.BatchEncoding({"input_ids": [ids]}, tensor_type="pt")["input_ids"]
        self._warn_declined(args[0] if args else kwargs.get("text"), kwargs)
        return self._tokenizer.encode(*args, **kwargs)


class NemotronHMultimodalInputProcessor(
    BaseMultimodalInputProcessor, BaseMultimodalDummyInputsBuilder
):
    supports_tokenization_cache = True
    media_tokenizer = _NemotronMediaTokenizer
    _media_encoder: _NemotronMediaTokenizer | None = None
    supports_token_id_mm_expansion: ClassVar[bool] = True

    # Keep the lock off the instance so the processor stays picklable.
    _text_length_lock = threading.Lock()

    @property
    def supported_modalities(self) -> frozenset[str]:
        modalities = super().supported_modalities
        if getattr(self, "_audio_extractor", None) is None or getattr(
            self, "_mm_encoder_only", False
        ):
            return modalities - {"audio"}
        return modalities

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        metadata = super().get_mm_item_metadata(prompt_token_ids, multimodal_data, mm_item_order)
        image = multimodal_data.get("image")
        if metadata is not None and image and all(m == "image" for m, _ in metadata.item_refs):
            prefix = self._image_prefix_tokens
            pixels = image.get("pixel_values")
            if prefix is None:
                return metadata
            if (sizes := image.get("image_sizes")) is not None:
                if len(sizes) == len(metadata.item_refs):
                    costs = calc_seq_lens(sizes, self.patch_size)
                    return replace(
                        metadata,
                        encoder_token_lengths=[costs[i] + prefix for _, i in metadata.item_refs],
                    )
            elif isinstance(pixels, torch.Tensor) and pixels.ndim == 4:
                size = (pixels.shape[-2], pixels.shape[-1])
                tile_cost = calc_seq_len(size, self.patch_size) + prefix
                if len(metadata.item_refs) == 1:
                    return replace(metadata, encoder_token_lengths=[len(pixels) * tile_cost])
                # Fixed tiles each produce the same number of projected tokens.
                lengths = metadata.output_embedding_lengths
                tokens = calc_seq_len(size, self.spatial_merge_size)
                if (
                    lengths is not None
                    and tokens > 0
                    and sum(lengths) == len(pixels) * tokens
                    and all(length > 0 and length % tokens == 0 for length in lengths)
                ):
                    return replace(
                        metadata,
                        encoder_token_lengths=[length // tokens * tile_cost for length in lengths],
                    )
        audio = multimodal_data.get("audio")
        # EVS merge also carries full prompt IDs for image/audio requests.
        # Selecting individual items would require rebuilding that prompt stream.
        if metadata is not None and isinstance(audio, dict) and audio.get("evs_ids") is None:
            # One audio item can contain several clips. Video's embedded audio
            # stays in its video bucket and retains the model's AV interleave.
            clip_counts = audio.get("audio_num_clips")
            if clip_counts is None:
                return metadata
            clip_counts = clip_counts.cpu()
            audio["audio_num_clips"] = clip_counts
            clips = clip_counts.tolist()
            item_count = sum(m == "audio" for m, _ in metadata.item_refs)
            if len(clips) == item_count:
                packed = MultimodalItemPartition.packed(clips)
                metadata.input_partitions["audio"] = {
                    "input_audio_features": packed,
                    "feature_attention_mask": packed,
                    "audio_output_lengths": packed,
                    "audio_num_clips": MultimodalItemPartition.batched(),
                }
        return metadata

    def __init__(
        self,
        model_path: str,
        config: transformers.PretrainedConfig,
        tokenizer: transformers.PreTrainedTokenizerBase | None,
        trust_remote_code: bool = True,
        **kwargs,
    ):
        # Extract video_pruning_rate before passing kwargs to parent
        video_pruning_rate = kwargs.pop("video_pruning_rate", None) or 0.0

        super().__init__(
            model_path=model_path,
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        if not trust_remote_code:
            raise ValueError("trust_remote_code must be True for Phi4MM")

        self._config = config
        self._tokenizer = (
            tokenizer
            if tokenizer is not None
            else transformers.AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=trust_remote_code, use_fast=self.use_fast
            )
        )
        if self._tokenization_cache_requested:
            # Keep the caller's tokenizer for streaming and guided decoding.
            raw = self._tokenizer
            if type(raw) is TransformersTokenizer:
                raw = raw.tokenizer
            owner = SimpleNamespace(tokenizer=raw)
            self._init_media_tokenization_cache(owner)
            if isinstance(owner.tokenizer, _NemotronMediaTokenizer):
                self._media_encoder = owner.tokenizer
        self._processor = transformers.AutoImageProcessor.from_pretrained(
            model_path, trust_remote_code=trust_remote_code, use_fast=self.use_fast
        )
        self._model_path = model_path
        self._dtype = self.config.torch_dtype
        self.device = "cpu"

        self.image_size = self.config.force_image_size
        self.patch_size = self.config.patch_size
        self.downsample_ratio = self.config.downsample_ratio
        self.spatial_merge_size = int(self.patch_size / self.downsample_ratio)
        self.img_context_token_id = self.config.img_context_token_id
        self.num_image_token = int(
            (self.image_size // self.patch_size) ** 2 * (self.downsample_ratio**2)
        )
        self.video_pruning_rate = video_pruning_rate
        self.img_context_token = self.config.img_context_token
        self.video_context_token = self.config.video_context_token
        self.video_context_token_id = _resolve_video_context_token_id(self.config)
        # Nemotron 3.5 Super VL carries only `img_context_token`; fall back to the
        # InternVL `<img>`/`</img>` pair its processor uses.
        self.img_start_token = getattr(self.config, "img_start_token", "<img>")
        self.img_end_token = getattr(self.config, "img_end_token", "</img>")
        # Pre-tokenize special tokens for video EVS processing (following vLLM).
        # These may be multi-token under BPE, so we store the full ID list.
        self._img_start_token_ids = self.tokenizer.encode(
            self.img_start_token, add_special_tokens=False
        )
        self._img_end_token_ids = self.tokenizer.encode(
            self.img_end_token, add_special_tokens=False
        )
        self._img_context_token_ids = self.tokenizer.encode(
            self.img_context_token, add_special_tokens=False
        )
        # Pre-tokenize the user-facing "<video>" placeholder string. NOTE this may
        # be a multi-token BPE sequence (e.g. [1060, 24073, 1062]) rather than
        # `video_context_token_id`, because `<video>` is typically not registered
        # as an added special token in the HF tokenizer. The per-tubelet EVS
        # marker is resolved separately from the user-facing placeholder. The fast
        # path (token IDs & MM data) searches for this subsequence in the
        # caller's `prompt_token_ids`.
        self._video_placeholder_token_ids = self.tokenizer.encode(
            self.video_context_token, add_special_tokens=False
        )
        # Keep single-ID aliases for backward compat.
        self.image_start_token_id = self._img_start_token_ids[0]
        self.image_end_token_id = self._img_end_token_ids[0]

        # Detect dynamic resolution from config.
        self.dynamic_tiler = None
        self._text_length_memo: OrderedDict[tuple[bytes, int], int] = OrderedDict()
        vision_args = getattr(getattr(config, "vision_config", None), "args", None)
        self._image_prefix_tokens = (
            sum(radio_prefix_token_counts(SimpleNamespace(**vision_args)))
            if isinstance(vision_args, dict) and "cls_token_per_teacher" in vision_args
            else None
        )
        if isinstance(vision_args, dict) and "min_num_patches" in vision_args:
            pixel_shuffle_version = config.ps_version
            if pixel_shuffle_version != "v2":
                raise NotImplementedError(
                    "Dynamic resolution (enabled via `vision_config.min_num_patches`) only supports "
                    f"`config.ps_version='v2'. Got {pixel_shuffle_version=}."
                )
            # Nemotron 3.5 Super VL states the context length only on the inner
            # `llm_config`, with no top-level `max_sequence_length`.
            max_model_len = getattr(config, "max_sequence_length", None)
            if max_model_len is None:
                max_model_len = config.llm_config.max_position_embeddings
            self.dynamic_tiler = DynamicResolutionImageTiler(
                max_model_len=max_model_len,
                patch_size=self.patch_size,
                downsample_ratio=self.downsample_ratio,
                min_num_patches=vision_args["min_num_patches"],
                max_num_patches=vision_args["max_num_patches"],
                norm_mean=config.norm_mean,
                norm_std=config.norm_std,
            )
            logger.info("Dynamic resolution enabled for Nemotron H multimodal input processor")

        # Video temporal compression and sizing config.
        vision_config = getattr(config, "vision_config", config)
        self.video_temporal_patch_size = getattr(vision_config, "video_temporal_patch_size", 1)
        # Tile-based (InternVL-style) checkpoints state the video sizing on
        # `vision_config`. Patch-based ones (Nemotron 3.5 Super VL) state it on the
        # image processor instead, and that processor has no `max_num_tiles`, so the
        # tile fallback in `_process_videos_frames` cannot serve them.
        video_sizing = vision_config if hasattr(self.processor, "max_num_tiles") else self.processor
        self.video_maintain_aspect_ratio = getattr(
            video_sizing, "video_maintain_aspect_ratio", False
        )
        # Resolve video target size: video_target_num_patches or video_target_img_size.
        target_num_patches = getattr(video_sizing, "video_target_num_patches", None)
        target_img_size = getattr(video_sizing, "video_target_img_size", None)
        if target_num_patches is not None and target_img_size is not None:
            raise ValueError(
                "Exactly one of video_target_num_patches or "
                "video_target_img_size must be set, got both"
            )
        if target_num_patches is not None:
            self.video_target_num_patches = target_num_patches
        elif target_img_size is not None:
            base_patches = math.ceil(target_img_size / self.patch_size)
            self.video_target_num_patches = base_patches * base_patches
        else:
            self.video_target_num_patches = None

        # The original model used a "This is a video:\n" prefix before frame separators.
        # Newer models may not. Unfortunately, both map to the same "NemotronH_Nano_VL_V2"
        # transformers architecture, so the only way to distinguish is via the presence / absence
        # of certain fields.
        self._add_video_prefix = self.video_target_num_patches is None

        # Normalization mean/std for video frames (used by video_to_pixel_values).
        self._video_norm_mean = torch.tensor(config.norm_mean).reshape(3, 1, 1)
        self._video_norm_std = torch.tensor(config.norm_std).reshape(3, 1, 1)

        self._audio_extractor = None
        self._sound_context_token = getattr(config, "sound_context_token", AUDIO_PLACEHOLDER)
        # At time of writing (03/09/2026), these were not included in the config.
        self._sound_start = "<so_start>"
        self._sound_end = "<so_end>"
        self._sound_context_token_id = getattr(config, "sound_context_token_id", None)
        self._sound_start_token_id = None
        self._sound_end_token_id = None
        sound_config = getattr(config, "sound_config", None)
        if sound_config is not None:
            try:
                import librosa  # noqa: F401
            except ImportError:
                raise ImportError(
                    "Audio support requires the `librosa` package. "
                    "Install it with: pip install librosa"
                )
            self._audio_extractor = ParakeetExtractor(sound_config)
            if self._sound_context_token_id is None:
                self._sound_context_token_id = self.tokenizer.encode(
                    self._sound_context_token, add_special_tokens=False
                )[0]
            self._sound_start_token_id = self.tokenizer.encode(
                self._sound_start, add_special_tokens=False
            )[0]
            self._sound_end_token_id = self.tokenizer.encode(
                self._sound_end, add_special_tokens=False
            )[0]

    @property
    def config(self) -> transformers.PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> transformers.PreTrainedTokenizerBase:
        return self._tokenizer

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def processor(self) -> "_NemotronImageProcessor":
        return self._processor

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def get_cache_fingerprint(self) -> bytes:
        # EVS drops video tokens, which changes the encoder output and the token count.
        settings = serialize_item(("video_pruning_rate", self.video_pruning_rate))
        return blake3(super().get_cache_fingerprint() + settings).digest()

    def get_vocab_size(self):
        return self.config.llm_config.vocab_size

    def get_mm_special_token_ids(self) -> torch.Tensor:
        "Return multimodal special token ids for Nemotron H multimodal models."
        ids = list(self._img_start_token_ids) + list(self._img_end_token_ids)
        if self._sound_start_token_id is not None:
            ids.extend([self._sound_start_token_id, self._sound_end_token_id])
        return torch.tensor(ids)

    def get_mm_framing_token_ids(self):
        image = (self._img_start_token_ids,), (self._img_end_token_ids,)
        framing = {"image": image, "video": image}
        if self._sound_start_token_id is not None:
            # One token per sound marker, as the special token IDs above assume.
            sound = ([self._sound_start_token_id],), ([self._sound_end_token_id],)
            # A video whose audio the processor includes ends with the sound closing.
            framing.update(audio=sound, video=(image[0], image[1] + sound[1]))
        if self.video_pruning_rate > 0:
            # With EVS only the first framed part of a video holds embedding slots.
            del framing["video"]
        return framing

    def get_mm_token_ids(self):
        ids = [self.img_context_token_id]
        if self._sound_context_token_id is not None:
            ids.append(self._sound_context_token_id)
        return torch.tensor(ids, dtype=torch.int32)

    def get_text_with_mm_placeholders(self, mm_counts: Dict[str, int]) -> str:
        """Return minimal placeholder text for the given multimodal item counts,
        so that the HF processor can be called with (dummy_text, mm_data)
        without error. Used when processing tokenized prompt + MM data.

        Args:
            mm_counts (Dict[str, int]): A mapping of each multimodal modality
                name (`'image'`, `'video'`, `'audio'`) to the count of items
                for that modality that need corresponding placeholders in the
                dummy text.

        Returns:
            str: A minimal placeholder string containing the correct number
                and type of multimodal placeholders, suitable for passing
                along with mm_data to the Hugging Face processor.
        """
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)
        num_audios = mm_counts.get("audio", 0)
        parts: List[str] = []
        parts.extend([self.img_context_token] * num_images)
        parts.extend([self.video_context_token] * num_videos)
        parts.extend([self._sound_context_token] * num_audios)
        return "".join(parts)

    # ------------------------------------------------------------------
    # Tokenized+MM fast path: expand placeholder tokens in token IDs
    # ------------------------------------------------------------------

    def expand_prompt_token_ids_for_mm(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
        hf_processor_mm_kwargs: Optional[Dict[str, Any]] = None,
        mm_data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[int], Optional[Dict[str, Dict[str, Any]]]]:
        """Expand MM placeholder tokens in `prompt_token_ids` so that each
        single placeholder is replaced by the corresponding number of
        multimodal feature tokens.

        This is used when processing a tokenized prompt plus multimodal data,
        without calling the full HuggingFace processor. Detects which modality
        is present by scanning for placeholder token IDs and dispatches to the
        matching per-modality expansion helper. Nemotron H multimodal models allow
        only one modality per request, so this raises `ValueError` if
        placeholders for more than one modality are found.

        Args:
            prompt_token_ids (List[int]): The input prompt token IDs with
                image / video / audio placeholder tokens.
            num_mm_tokens_per_placeholder (List[int]): For each MM placeholder
                in `prompt_token_ids`, specifies the total number of MM tokens
                (including modality-specific start/end special tokens) that
                the placeholder should expand to in the processed prompt.
            hf_processor_mm_kwargs (Optional[Dict[str, Any]]): Optional
                dictionary of HF processor kwargs. Not currently consulted by
                the Nemotron H expansion (kept for interface compatibility with
                other implementations of `expand_prompt_token_ids_for_mm`).
            mm_data (Optional[Dict[str, Any]]): The original
                `multi_modal_data` dict (`{"image": [...], "video": [...],
                "audio": [...]}`). Required by the video path for frame
                separator text reconstruction from per-video metadata; the
                image and audio paths don't use it.

        Returns:
            Tuple[List[int], Optional[Dict[str, Dict[str, Any]]]]:
                `expanded_ids` (List[int]) — prompt token IDs where each MM
                placeholder has been replaced/expanded with the appropriate
                number of MM feature tokens (plus frame separator tokens for
                video).
                `mm_data_updates` (Optional[Dict]) — additional fields to
                merge into `extra_processed_inputs["multimodal_data"]`.
                Currently non-None for EVS-enabled image/audio/video requests,
                in which case it carries a modality-specific `evs_ids` tensor.
        """
        # Detect modality primarily from `mm_data`, which is authoritative and
        # independent of tokenizer quirks. The token-scanning fallback is only
        # used when `mm_data` is absent (shouldn't happen in the fast path, but
        # kept as a safety net). Token scanning is fragile for video because
        # `<video>` is typically not registered as an added special token and
        # thus BPE-decomposes differently depending on trailing context — see
        # the two-tier matching strategy in `_expand_video_placeholders_in_token_ids`.
        mm_data = mm_data or {}
        if mm_data:
            has_image = "image" in mm_data and bool(mm_data["image"])
            has_video = "video" in mm_data and bool(mm_data["video"])
            has_audio = "audio" in mm_data and bool(mm_data["audio"])
        else:
            has_image = self.img_context_token_id in prompt_token_ids
            has_video = self._contains_video_placeholder(prompt_token_ids)
            has_audio = (
                self._sound_context_token_id is not None
                and self._sound_context_token_id in prompt_token_ids
            )

        active_count = sum([has_image, has_video, has_audio])
        if active_count > 1:
            raise ValueError(
                "Nemotron H multimodal models do not support multiple modalities in the same prompt yet."
            )
        if active_count == 0:
            return prompt_token_ids, None

        if has_image:
            expanded = self._expand_image_placeholders_in_token_ids(
                prompt_token_ids, num_mm_tokens_per_placeholder
            )
            mm_data_updates = None
            if self.video_pruning_rate > 0:
                mm_data_updates = {
                    "image": {
                        "evs_ids": torch.tensor(expanded, dtype=torch.long),
                    },
                }
            return expanded, mm_data_updates
        if has_audio:
            expanded = self._expand_audio_placeholders_in_token_ids(
                prompt_token_ids, num_mm_tokens_per_placeholder
            )
            mm_data_updates = None
            if self.video_pruning_rate > 0:
                mm_data_updates = {
                    "audio": {
                        "evs_ids": torch.tensor(expanded, dtype=torch.long),
                    },
                }
            return expanded, mm_data_updates
        # has_video -- reuse `mm_data` already extracted above for detection.
        expanded_ids, evs_ids_tensor = self._expand_video_placeholders_in_token_ids(
            prompt_token_ids, num_mm_tokens_per_placeholder, mm_data or None
        )
        mm_data_updates: Optional[Dict[str, Dict[str, Any]]] = None
        if evs_ids_tensor is not None:
            mm_data_updates = {"video": {"evs_ids": evs_ids_tensor}}
        return expanded_ids, mm_data_updates

    def _contains_video_placeholder(self, prompt_token_ids: List[int]) -> bool:
        """Return True if `_video_placeholder_token_ids` appears as a
        contiguous subsequence of `prompt_token_ids`."""
        pattern = self._video_placeholder_token_ids
        if not pattern:
            return False
        pattern_len = len(pattern)
        for i in range(len(prompt_token_ids) - pattern_len + 1):
            if prompt_token_ids[i : i + pattern_len] == pattern:
                return True
        return False

    def _expand_single_token_placeholders(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
        *,
        context_token_id: int,
        start_token_ids: List[int],
        end_token_ids: List[int],
        modality_name: str,
    ) -> List[int]:
        """Shared per-placeholder expansion for modalities whose in-prompt
        marker is a single token ID (i.e. the tokenizer maps the placeholder
        string to exactly one token).

        Replaces each occurrence of `context_token_id` in `prompt_token_ids`
        with `start_token_ids + [context_token_id] * (N - num_start - num_end) + end_token_ids`,
        where `N = num_mm_tokens_per_placeholder[i]` is the total expanded
        length supplied for that placeholder, including its start and end tokens.

        Args:
            prompt_token_ids: Input prompt token IDs with single-token
                placeholders of `context_token_id`.
            num_mm_tokens_per_placeholder: One entry per placeholder;
                total expanded length (including start / end).
            context_token_id: Single token ID that marks each placeholder
                in the prompt (e.g. `img_context_token_id == 18`).
            start_token_ids: Tokens to emit before the repeated
                `context_token_id` run (e.g. `_img_start_token_ids == [19]`).
            end_token_ids: Tokens to emit after the repeated run
                (e.g. `_img_end_token_ids == [20]`).
            modality_name: Human-readable name (`"image"` / `"audio"`) used
                in error messages.

        Returns:
            The prompt token IDs with each placeholder replaced by
            `start + context*K + end`, where `K = N - len(start) - len(end)`.
        """
        num_start = len(start_token_ids)
        num_end = len(end_token_ids)

        expanded: List[int] = []
        idx = 0
        for tok in prompt_token_ids:
            if tok == context_token_id:
                if idx >= len(num_mm_tokens_per_placeholder):
                    raise ValueError(
                        f"More {modality_name} placeholder tokens in prompt "
                        f"than num_mm_tokens_per_placeholder entries: found "
                        f"{idx + 1} placeholders, "
                        f"num_mm_tokens_per_placeholder has "
                        f"{len(num_mm_tokens_per_placeholder)} entries."
                    )
                n = num_mm_tokens_per_placeholder[idx]
                num_context = n - num_start - num_end
                expanded.extend(start_token_ids)
                expanded.extend([context_token_id] * num_context)
                expanded.extend(end_token_ids)
                idx += 1
            else:
                expanded.append(tok)

        if idx != len(num_mm_tokens_per_placeholder):
            raise ValueError(
                f"Expected {len(num_mm_tokens_per_placeholder)} "
                f"{modality_name} placeholders, found {idx}."
            )
        return expanded

    def _expand_image_placeholders_in_token_ids(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
    ) -> List[int]:
        """Image expansion — thin wrapper around
        `_expand_single_token_placeholders` with image-specific tokens."""
        return self._expand_single_token_placeholders(
            prompt_token_ids,
            num_mm_tokens_per_placeholder,
            context_token_id=self.img_context_token_id,
            start_token_ids=self._img_start_token_ids,
            end_token_ids=self._img_end_token_ids,
            modality_name="image",
        )

    def _expand_audio_placeholders_in_token_ids(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
    ) -> List[int]:
        """Audio expansion — thin wrapper around
        `_expand_single_token_placeholders` with audio-specific tokens."""
        return self._expand_single_token_placeholders(
            prompt_token_ids,
            num_mm_tokens_per_placeholder,
            context_token_id=self._sound_context_token_id,
            start_token_ids=[self._sound_start_token_id],
            end_token_ids=[self._sound_end_token_id],
            modality_name="audio",
        )

    def _compute_video_shape_descriptor(
        self,
        video_frames: List[Image.Image | torch.Tensor] | np.ndarray,
    ) -> List[int]:
        """Compute the `video_size` descriptor `[num_frames, num_tiles, h, w]`
        from frame dimensions only, without running the pixel-processing
        pipeline.

        This mirrors the shape returned by `_process_videos_frames` but skips
        the expensive tensor construction, so the token-ID expansion path can
        cheaply derive per-frame token counts and frame separator strings.

        With `video_target_num_patches` set, target dimensions are computed via
        `get_video_target_size_and_feature_size`. Otherwise (HF-processor
        fallback), frames are assumed to be resized to `self.image_size` with
        a single tile per frame (`VIDEO_MAX_NUM_TILES == 1`).

        Args:
            video_frames (List[Image.Image]): The list of frames for a single
                video. Only the first frame's dimensions are inspected when
                `video_target_num_patches` is set.

        Returns:
            List[int]: `[num_frames, num_tiles_per_frame, h, w]`, where
                `num_tiles_per_frame` is always 1 for Nemotron H video paths.
        """
        num_frames = len(video_frames)
        if self.video_target_num_patches is not None:
            orig_w, orig_h = _get_media_dimensions(video_frames[0])
            target_w, target_h, _ = get_video_target_size_and_feature_size(
                orig_w=orig_w,
                orig_h=orig_h,
                target_patches=self.video_target_num_patches,
                maintain_aspect_ratio=self.video_maintain_aspect_ratio,
                patch_size=self.patch_size,
                downsample_ratio=self.downsample_ratio,
            )
            return [num_frames, 1, target_h, target_w]
        return [num_frames, 1, self.image_size, self.image_size]

    def _expand_video_placeholders_in_token_ids(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
        mm_data: Optional[Dict[str, Any]],
    ) -> Tuple[List[int], Optional[torch.Tensor]]:
        """Replace each `<video>` placeholder in `prompt_token_ids` with the
        full per-frame expansion (optional "This is a video:\\n" prefix,
        then for each frame/tubelet: frame separator text tokens, `<img>`,
        `<image>` repeated per-frame-N times, `</img>`).

        The `<video>` placeholder is located by a **two-tier** strategy that
        mirrors vLLM's `_apply_prompt_updates`:

          1. Token-level subsequence match against
             `self._video_placeholder_token_ids` (the result of tokenizing
             `"<video>"` in isolation at init time).

          2. If token-level matching fails to find all `len(videos)`
             occurrences (typically because BPE merged the trailing `>` of
             `<video>` with the following character into a different token
             ID), decode the prompt back to text, split on the literal
             `"<video>"` string, and re-encode each segment.

        When EVS is enabled (`self.video_pruning_rate > 0`), a **parallel
        `evs_ids` stream** is also produced — same surrounding context (text
        segments, frame separators, `<img>`/`</img>` wrappers), but with a
        single `video_context_token_id` per tubelet instead of
        `img_context_token_id*num_tokens`. This matches the evs_ids built by
        `_process_video_prompts` in the non-fast-path and is consumed by
        `merge_evs_mm_embeds` at LLM forward time.

        Args:
            prompt_token_ids (List[int]): The input prompt token IDs with
                `<video>` placeholders.
            num_mm_tokens_per_placeholder (List[int]): For each video
                placeholder, the total number of MM tokens produced by
                the processor. Video expansion reads the frame data directly.
            mm_data (Optional[Dict[str, Any]]): The original
                `multi_modal_data` dict, threaded through by the fast-path
                pipeline as a dedicated argument on
                `expand_prompt_token_ids_for_mm`. Must contain a `"video"`
                entry with `VideoData`-like items (`.frames`, `.metadata`).
                Required; cannot be reconstructed from `prompt_token_ids`
                alone because frame separators depend on per-video metadata.

        Returns:
            Tuple[List[int], Optional[torch.Tensor]]:
                `expanded_ids` (List[int]) — prompt token IDs with each
                `<video>` placeholder replaced by its full per-frame token
                sequence.
                `evs_ids` (Optional[torch.Tensor]) — parallel stream with one
                `video_context_token_id` placeholder per tubelet when EVS is
                enabled; `None` otherwise.

        Raises:
            ValueError: If `mm_data` is `None`, or if the number of
                `<video>` placeholders does not match the number of videos
                in `mm_data`.
        """
        if mm_data is None:
            raise ValueError(
                "Video expansion requires multi_modal_data (passed as the "
                "`mm_data` argument of expand_prompt_token_ids_for_mm)."
            )

        videos = mm_data.get("video", [])
        if not isinstance(videos, list):
            videos = [videos]

        evs_enabled = self.video_pruning_rate > 0

        # Pre-compute per-video expansion token sequences for BOTH streams.
        # Surrounding context (prefix, frame separators, <img>/</img>) is
        # byte-for-byte identical; only the per-tubelet MM content differs.
        #
        video_expansions: List[List[int]] = []
        video_evs_expansions: Optional[List[List[int]]] = [] if evs_enabled else None
        for video_data in videos:
            # `video_data` comes in two shapes:
            #   - A `VideoData`-like object (with `.frames` / `.metadata` /
            #     `.audio` attributes) — the production case (openai_server
            #     wraps video inputs this way).
            #   - A plain list of frames (no metadata) — the defensive
            #     fallback when callers pass raw frames directly.
            # `getattr` with a default handles both uniformly.
            frames = getattr(video_data, "frames", video_data)
            metadata = getattr(video_data, "metadata", None)
            audio = getattr(video_data, "audio", None)

            video_size = self._compute_video_shape_descriptor(frames)
            # When EVS is enabled, `_compute_token_numbers_per_video`
            # returns the dummy pattern [K_pre_evs, 0, 0, ...] — same shape
            # the str-replacement-path uses to size `input_ids` pre-EVS-merge;
            # `merge_evs_mm_embeds` rewrites it at forward time.
            tokens_per_frame = self._compute_token_numbers_per_video([video_size])[0]
            frame_seps = self._get_frame_separators([video_size], [metadata])[0]

            expansion: List[int] = []
            evs_expansion: Optional[List[int]] = [] if evs_enabled else None
            if self._add_video_prefix:
                prefix_ids = self.tokenizer.encode("This is a video:\n", add_special_tokens=False)
                expansion.extend(prefix_ids)
                if evs_expansion is not None:
                    evs_expansion.extend(prefix_ids)
            for frame_sep, num_tokens in zip(frame_seps, tokens_per_frame, strict=True):
                sep_ids = self.tokenizer.encode(frame_sep, add_special_tokens=False)
                expansion.extend(sep_ids)
                expansion.extend(self._img_start_token_ids)
                expansion.extend([self.img_context_token_id] * num_tokens)
                expansion.extend(self._img_end_token_ids)
                if evs_expansion is not None:
                    evs_expansion.extend(sep_ids)
                    evs_expansion.extend(self._img_start_token_ids)
                    evs_expansion.append(self.video_context_token_id)
                    evs_expansion.extend(self._img_end_token_ids)

            # If audio was extracted from this video, append <so_start><so_embedding>*M<so_end>
            # so the prompt has placeholder slots for audio embeddings produced by
            # _interleave_video_audio_embeddings at forward time. Reuse
            # _get_num_tokens_per_audio for M; this keeps
            # the count consistent with audio expansion and avoids
            # an unnecessary librosa.resample (we only need the resampled length, not
            # the resampled samples themselves).
            # Audio is NOT pruned by EVS, so both streams need identical audio slots.
            if audio is not None and self._audio_extractor is not None:
                num_audio_context = self._get_num_tokens_per_audio(
                    audio=(audio.samples, audio.sample_rate)
                )
                audio_ids = (
                    [self._sound_start_token_id]
                    + [self._sound_context_token_id] * num_audio_context
                    + [self._sound_end_token_id]
                )
                expansion.extend(audio_ids)
                if evs_expansion is not None:
                    evs_expansion.extend(audio_ids)

            video_expansions.append(expansion)
            if video_evs_expansions is not None and evs_expansion is not None:
                video_evs_expansions.append(evs_expansion)

        # Dispatch by placeholder token length:
        #
        #   - len == 1: `<video>` is a single added special token, stable
        #     across BPE boundaries — token-level subsequence matching is
        #     always correct, no fallback needed.
        #
        #   - len > 1: `<video>` decomposes into multiple BPE tokens whose
        #     last token can merge with the following character (e.g. `>` +
        #     `\n` fuses into a different token ID), so token-level search
        #     is unreliable. Go straight to the text-level path: decode,
        #     split on the literal `<video>` string, re-encode each segment.
        if len(self._video_placeholder_token_ids) == 1:
            expanded_ids, evs_ids_list = self._token_level_video_replace(
                prompt_token_ids, video_expansions, video_evs_expansions
            )
        else:
            expanded_ids, evs_ids_list = self._text_level_video_replace(
                prompt_token_ids, video_expansions, video_evs_expansions
            )

        evs_ids_tensor = (
            torch.tensor(evs_ids_list, dtype=torch.long) if evs_ids_list is not None else None
        )
        return expanded_ids, evs_ids_tensor

    def _token_level_video_replace(
        self,
        prompt_token_ids: List[int],
        video_expansions: List[List[int]],
        video_evs_expansions: Optional[List[List[int]]] = None,
    ) -> Tuple[List[int], Optional[List[int]]]:
        """Scan `prompt_token_ids` for each `<video>` placeholder as a
        single-token match and splice in the per-video expansion(s).

        Only called when `len(self._video_placeholder_token_ids) == 1`, so
        the placeholder is a stable added special token and a plain ID
        scan is reliable — no BPE boundary merging to worry about.

        Raises `ValueError` if the number of matches doesn't equal the
        number of videos (indicates malformed input, not a fallback case).

        When `video_evs_expansions` is provided (EVS), both streams are
        produced in parallel: outside MM chunks each token is copied into
        both streams; at each match, `video_expansions[i]` goes into
        `expanded` and `video_evs_expansions[i]` goes into `evs`.
        """
        placeholder_id = self._video_placeholder_token_ids[0]
        expanded: List[int] = []
        evs: Optional[List[int]] = [] if video_evs_expansions is not None else None
        video_idx = 0
        for tok in prompt_token_ids:
            if tok == placeholder_id:
                if video_idx >= len(video_expansions):
                    raise ValueError(
                        f"Video expansion: prompt_token_ids contains more "
                        f"'<video>' placeholders than videos "
                        f"({len(video_expansions)})."
                    )
                expanded.extend(video_expansions[video_idx])
                if evs is not None:
                    evs.extend(video_evs_expansions[video_idx])
                video_idx += 1
            else:
                expanded.append(tok)
                if evs is not None:
                    evs.append(tok)

        if video_idx != len(video_expansions):
            raise ValueError(
                f"Video expansion: prompt_token_ids contains {video_idx} "
                f"'<video>' placeholder(s), but mm_data has "
                f"{len(video_expansions)} video(s)."
            )
        return expanded, evs

    def _text_level_video_replace(
        self,
        prompt_token_ids: List[int],
        video_expansions: List[List[int]],
        video_evs_expansions: Optional[List[List[int]]] = None,
    ) -> Tuple[List[int], Optional[List[int]]]:
        """Fallback used when token-level subsequence matching fails because
        BPE merged the `<video>` placeholder with its trailing context.

        Decode `prompt_token_ids` back to text, split on the literal
        `<video>` string, re-tokenize each segment, and interleave with the
        per-video expansions. Correctness-preserving but does incur a
        decode/encode round-trip on CPU.

        When `video_evs_expansions` is provided (EVS), both streams are
        produced: each non-MM segment is tokenized once and emitted into
        both streams; at each placeholder boundary, `video_expansions[i]` is
        appended to `expanded` and `video_evs_expansions[i]` to `evs`.
        """
        text: str = self.tokenizer.decode(prompt_token_ids, skip_special_tokens=False)
        assert isinstance(text, str)
        placeholder = self.video_context_token  # "<video>"
        segments = text.split(placeholder)
        num_placeholders = len(segments) - 1
        if num_placeholders != len(video_expansions):
            raise ValueError(
                f"Video expansion: decoded prompt text contains "
                f"{num_placeholders} '{placeholder}' placeholders, but "
                f"mm_data has {len(video_expansions)} videos."
            )

        expanded: List[int] = []
        evs: Optional[List[int]] = [] if video_evs_expansions is not None else None
        for i, segment in enumerate(segments):
            if segment:
                seg_ids = self.tokenizer.encode(segment, add_special_tokens=False)
                expanded.extend(seg_ids)
                if evs is not None:
                    evs.extend(seg_ids)
            if i < num_placeholders:
                expanded.extend(video_expansions[i])
                if evs is not None and video_evs_expansions is not None:
                    evs.extend(video_evs_expansions[i])
        return expanded, evs

    def _process_images(
        self, images: List[Image.Image | torch.Tensor], text_prompt: str
    ) -> Tuple[Dict[str, Any], str]:
        # Multiple images can be processed in one call.
        processed_images = self.processor(images=images, return_tensors="pt").to(self.device)

        # Prepare text prompt for image modality.
        parts = text_prompt.split(self.img_context_token)
        if len(parts) - 1 != len(processed_images["num_patches"]):
            raise ValueError(
                f"Number of {self.img_context_token} tokens ({len(parts) - 1}) doesn't match "
                f"num_patches_list length ({len(processed_images['num_patches'])})"
            )
        processed_query = parts[0]
        for num_patches, part in zip(processed_images["num_patches"], parts[1:]):
            feature_size = num_patches * self.num_image_token
            image_repl = (
                self.img_start_token + self.img_context_token * feature_size + self.img_end_token
            )
            processed_query += image_repl + part

        return processed_images, processed_query

    def _plan_dynamic_images(
        self,
        images: Sequence[Image.Image | torch.Tensor],
        prompt: str | Sequence[int],
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        """Return the target (height, width) and the token count of each image.

        The text of the request and its other images decide the size of an
        image. The plan reads the image dimensions only, so the item key and
        the processor get one plan from the request's inputs. `prompt` is the
        text of the request with its image markers, or its token IDs.
        """
        if isinstance(prompt, str):
            sans_images = prompt.replace(self.img_context_token, "")
            # Reuse token counts across interleaved plans without retaining prompt text.
            text_key = (
                blake3(sans_images.encode("utf-8", "surrogatepass")).digest(),
                len(sans_images),
            )
            memo = self._text_length_memo
            with self._text_length_lock:
                text_prompt_length = memo.get(text_key)
            if text_prompt_length is None:
                text_prompt_length = len(
                    self.tokenizer.encode(sans_images, add_special_tokens=False)
                )
                with self._text_length_lock:
                    if len(memo) == 64 and text_key not in memo:
                        memo.popitem(last=False)
                    memo[text_key] = text_prompt_length
        else:
            text_prompt_length = len(prompt) - len(images)
        tiler = self.dynamic_tiler
        budget = tiler.max_num_tokens_available(text_prompt_length)
        pixels = tiler.patch_pixel_size
        params_list = tiler.compute_params(images, budget)
        return (
            [(p.patch_size[1] * pixels, p.patch_size[0] * pixels) for p in params_list],
            [p.num_embeddings for p in params_list],
        )

    def get_mm_item_hash_inputs(
        self,
        modality: str,
        items: Sequence[Any],
        inputs: Mapping[str, Any],
    ) -> List[Dict[str, Any]]:
        settings = super().get_mm_item_hash_inputs(modality, items, inputs)
        # The processor plans from the token IDs when the request carries them.
        prompt = inputs.get("prompt_token_ids")
        if prompt is None:
            prompt = inputs.get("prompt")
        if modality == "image" and self.dynamic_tiler is not None and prompt is not None:
            # The encoder gets raw pixels and this size, which the request decides.
            for entry, size in zip(settings, self._plan_dynamic_images(items, prompt)[0]):
                entry["image_sizes"] = size
        return settings

    def _process_images_dynamic(
        self,
        images: List[Image.Image | torch.Tensor],
        text_prompt: str,
        prompt_token_ids: list[int] | None = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Process images using dynamic resolution tiling.

        Converts images to raw tensors and computes target sizes; resize,
        normalize, and patch rearrangement are deferred to the vision encoder.
        """
        raw_tensors = [_media_to_raw_chw(img) for img in images]
        image_sizes, num_tokens_per_image = self._plan_dynamic_images(
            raw_tensors, text_prompt if prompt_token_ids is None else prompt_token_ids
        )

        # Build text prompt with per-image token counts.
        parts = text_prompt.split(self.img_context_token)
        if len(parts) - 1 != len(images):
            raise ValueError(
                f"Number of {self.img_context_token} tokens ({len(parts) - 1}) doesn't match "
                f"the number of images ({len(images)})"
            )
        processed_query = parts[0]
        for num_tokens, part in zip(num_tokens_per_image, parts[1:]):
            image_repl = (
                self.img_start_token + self.img_context_token * num_tokens + self.img_end_token
            )
            processed_query += image_repl + part

        processed_data = {
            "pixel_values": raw_tensors,
            "num_patches": torch.tensor([len(images)]),
            "image_sizes": image_sizes,
            "num_tokens_per_image": num_tokens_per_image,
        }
        return processed_data, processed_query

    def _process_videos_frames(
        self, videos: List[List[Image.Image | torch.Tensor] | np.ndarray]
    ) -> Dict[str, Any]:
        """Process video frames using custom video preprocessing.

        Uses video_to_pixel_values for proper resize (optionally
        aspect-ratio-preserving) and mean/std normalization, matching vLLM.
        Falls back to the HF image processor when video_target_num_patches
        is not configured.
        """
        num_patches_list = []
        pixel_values_list = []
        video_size_list = []
        for video in videos:
            if isinstance(video, np.ndarray):
                video = [Image.fromarray(frame) for frame in video]
            num_frames = len(video)

            if self.video_target_num_patches is not None:
                pixel_values = video_to_pixel_values(
                    video,
                    input_size=self.image_size,
                    video_target_num_patches=self.video_target_num_patches,
                    video_maintain_aspect_ratio=self.video_maintain_aspect_ratio,
                    patch_size=self.patch_size,
                    downsample_ratio=self.downsample_ratio,
                    norm_mean=self._video_norm_mean,
                    norm_std=self._video_norm_std,
                )
                t, _, h, w = pixel_values.shape
                num_patches_list.append(torch.tensor([num_frames]))
                pixel_values_list.append(pixel_values)
                video_size_list.append([num_frames, t // num_frames, h, w])
            else:
                # Fallback: use HF image processor with VIDEO_MAX_NUM_TILES.
                orig_max_num_tiles = self.processor.max_num_tiles
                # Several video code paths all assume a single tile per frame.
                # Increasing this constant would require updating those paths
                # accordingly — multi-tile video expansion isn't currently supported and the
                # prompt-side MM counts would diverge from the vision encoder's output.
                # Guard against accidental change.
                assert VIDEO_MAX_NUM_TILES == 1, (
                    "Nemotron H video paths assume a single tile per frame; see comment above."
                )
                self.processor.max_num_tiles = VIDEO_MAX_NUM_TILES
                try:
                    processed_images = self.processor(images=video, return_tensors="pt").to(
                        self.device
                    )
                finally:
                    self.processor.max_num_tiles = orig_max_num_tiles

                t, _, h, w = processed_images["pixel_values"].shape
                num_patches_list.append(processed_images["num_patches"])
                pixel_values_list.append(processed_images["pixel_values"])
                video_size_list.append([num_frames, t // num_frames, h, w])

        # When aspect-ratio-preserving resize is active, different videos may have different (H, W).
        # Keep per-video tensors to avoid a concat mismatch; fall back to a flat tensor when all
        # shapes agree.
        shapes = {pv.shape[1:] for pv in pixel_values_list}
        if len(shapes) == 1:
            all_pixel_values = torch.cat(pixel_values_list, dim=0)
        else:
            # Store as a list - `_encode_temporal_video` handles both layouts.
            all_pixel_values = pixel_values_list
        result = {
            "num_patches": torch.tensor(
                [sum(np) if isinstance(np, torch.Tensor) else np.item() for np in num_patches_list]
            ),
            "pixel_values": all_pixel_values,
            "video_size": video_size_list,
        }

        return result

    def _get_frame_separators(
        self, video_size_lst: List[Tuple], video_metadatas: List[Dict[str, Any] | None]
    ) -> List[List[str]]:
        """Build per-tubelet (or per-frame when T=1) separator strings.

        When video_temporal_patch_size > 1, groups T consecutive frames into a
        single separator matching vLLM's `get_video_repl` format.
        """
        T = self.video_temporal_patch_size
        frame_separators_lst = []
        for metadata, video_size in zip(video_metadatas, video_size_lst):
            num_frames = video_size[0]

            if metadata is not None:
                metadata_fps = metadata["fps"]
                frame_duration_ms = int(1000.0 / metadata_fps)
                frames_indices = metadata["frames_indices"]
                timestamps = [int(fi) * frame_duration_ms / 1000.0 for fi in frames_indices]

                if T > 1:
                    frame_separators = self._build_tubelet_separators(timestamps, frames_indices, T)
                else:
                    frame_separators = [
                        f"Frame {i + 1} sampled at {ts:.2f} seconds: "
                        for i, ts in enumerate(timestamps)
                    ]
            else:
                if T > 1:
                    num_tubelets = math.ceil(num_frames / T)
                    frame_separators = [
                        ("\n" if t > 0 else "") + f"Frame {t + 1}: " for t in range(num_tubelets)
                    ]
                else:
                    frame_separators = [f"Frame {i + 1}: " for i in range(num_frames)]
            frame_separators_lst.append(frame_separators)

        return frame_separators_lst

    @staticmethod
    def _build_tubelet_separators(
        timestamps: List[float],
        frames_indices: List[int],
        T: int,
    ) -> List[str]:
        """Build frame separator strings for tubelets of T frames.

        For T > 1:
        `"Frame 1 and frame 2 sampled at X.XX and Y.YY seconds: "`
        """
        num_frames = len(timestamps)
        separators = []
        for group_idx, i in enumerate(range(0, num_frames, T)):
            group_frames = []
            for j in range(T):
                frame_idx = i + j
                if frame_idx < num_frames:
                    ts = timestamps[frame_idx]
                    frame_str = "Frame" if j == 0 else "frame"
                    group_frames.append(f"{frame_str} {frame_idx + 1} sampled at {ts:.2f} seconds")
            if group_frames:
                sep = " and ".join(group_frames) + ": "
                if group_idx > 0:
                    sep = "\n" + sep
                separators.append(sep)
        return separators

    def _process_video_prompts(
        self,
        split_text_prompt: List[str],
        num_tokens_per_frame_lst: List[List[int] | None],
        frame_separators_lst: List[List[str]],
    ) -> Tuple[str, Optional[torch.Tensor]]:
        # Process videos one by one to get correct processed_query.
        processed_query = []
        evs_token_ids: List[int] = []
        for video_index, (num_tokens_per_frame, frame_separators) in enumerate(
            zip(num_tokens_per_frame_lst, frame_separators_lst)
        ):
            # Prepare video and EVS query.
            processed_query.append(split_text_prompt[video_index])
            if self._add_video_prefix:
                processed_query.append("This is a video:\n")
            for frame_sep, num_tokens in zip(frame_separators, num_tokens_per_frame):
                frame_prompts = [
                    frame_sep,
                    self.img_start_token,
                    self.img_context_token * num_tokens,
                    self.img_end_token,
                ]
                processed_query.extend(frame_prompts)
            # Build EVS token IDs at the token-ID level (following vLLM's
            # get_video_repl approach) to avoid BPE splitting special tokens.
            # Each tubelet gets a single video_context_token_id placeholder
            # that merge_evs_mm_embeds will replace with the actual EVS count.
            if self.video_pruning_rate > 0:
                evs_token_ids.extend(
                    self.tokenizer.encode(split_text_prompt[video_index], add_special_tokens=False)
                )
                if self._add_video_prefix:
                    evs_token_ids.extend(
                        self.tokenizer.encode("This is a video:\n", add_special_tokens=False)
                    )
                for frame_sep in frame_separators:
                    evs_token_ids.extend(self.tokenizer.encode(frame_sep, add_special_tokens=False))
                    evs_token_ids.extend(self._img_start_token_ids)
                    evs_token_ids.append(self.video_context_token_id)
                    evs_token_ids.extend(self._img_end_token_ids)
        # Append the last part of the text prompt.
        processed_query.append(split_text_prompt[-1])

        if self.video_pruning_rate > 0:
            evs_token_ids.extend(
                self.tokenizer.encode(split_text_prompt[-1], add_special_tokens=False)
            )
            evs_ids = torch.tensor(evs_token_ids, dtype=torch.long)
        else:
            evs_ids = None

        return "".join(processed_query), evs_ids

    def _compute_token_numbers_per_video(self, video_size_lst: List[Tuple]) -> List[List[int]]:
        """Compute the number of embedding tokens per tubelet (or per frame when T=1).

        With `video_temporal_patch_size > 1`, T consecutive frames are grouped into tubelets, so the
        returned list has `ceil(num_frames / T)` entries instead of `num_frames`.
        """
        T = self.video_temporal_patch_size
        num_tokens_per_frame_lst = []
        for video_size in video_size_lst:
            num_frames = video_size[0]
            num_patches_per_frame = video_size[1]
            img_height = video_size[2]
            img_width = video_size[3]
            num_tubelets = math.ceil(num_frames / T) if T > 1 else num_frames

            # Compute per-frame (or per-tubelet) token count from actual frame dimensions, not the
            # default `self.num_image_token`, since video_target_num_patches may change the frame size.
            tokens_per_unit = int(
                (img_height * img_width // self.patch_size**2) * (self.downsample_ratio**2)
            )

            if self.video_pruning_rate > 0:
                desired_num_tokens = compute_retained_tokens_count(
                    video_size=(num_tubelets, num_patches_per_frame * img_height, img_width),
                    spatial_merge_size=self.spatial_merge_size,
                    pruning_ratio=self.video_pruning_rate,
                )
                # Dummy tokens; adjusted in VisionEncoder after EVS.
                num_tokens_per_frame = [desired_num_tokens] + [0] * (num_tubelets - 1)
            else:
                num_tokens_per_frame = [num_patches_per_frame * tokens_per_unit] * num_tubelets

            num_tokens_per_frame_lst.append(num_tokens_per_frame)
        return num_tokens_per_frame_lst

    def _prompt_item_refs(self, prompt: str, mm_data: Dict[str, Any]) -> List[Tuple[str, int]]:
        """Return the media items in the order of their markers in the prompt."""
        markers = {
            "image": self.img_context_token,
            "video": self.video_context_token,
            "audio": self._sound_context_token,
        }
        items = sorted(
            (match.start(), modality, i)
            for modality, marker in markers.items()
            if mm_data.get(modality) is not None
            for i, match in enumerate(re.finditer(re.escape(marker), prompt))
        )
        return [(modality, i) for _, modality, i in items]

    def _reject_mixed_evs(self, mm_data: Dict[str, Any]) -> None:
        """Reject a mixed-modality request under EVS before it is encoded."""
        if (
            self.video_pruning_rate > 0
            and sum(mm_data.get(m) is not None for m in ("image", "video", "audio")) > 1
        ):
            # Forward would fail the whole batch.
            raise ValueError(
                "EVS video pruning is not supported for mixed-modality "
                "requests (image/video/audio in the same prompt); set "
                "video_pruning_rate to 0 to serve them."
            )

    def call_with_token_ids(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        media = inputs["multi_modal_data"]
        # A modality without items is not in the request, as in
        # `expand_prompt_token_ids_for_mm`.
        if media.get("image") and media.get("video") and media.get("audio") is None:
            # EVS rejects a mixed request in either form, so that error is first.
            self._reject_mixed_evs(media)
            # Images and video frames share a feature token, so the two markers
            # in the caller's IDs give the item order. They are expanded in
            # place, and every other ID stays as supplied.
            ids = inputs["prompt_token_ids"]
            video_marker = self._video_placeholder_token_ids
            if len(video_marker) != 1:
                # The pieces of a split marker merge with the text next to it,
                # so replacing it would encode the caller's text again.
                raise ValueError(
                    "Cannot keep the prompt token IDs of a request with images and "
                    f"videos: {self.video_context_token} is not one token of this "
                    "tokenizer. Send the prompt as text."
                )
            markers = {
                self.img_context_token_id: self.img_context_token,
                video_marker[0]: self.video_context_token,
            }
            # The markers alone give the processed media and the item order.
            _, extra = self.call_with_text_prompt(
                {**inputs, "prompt": "".join(markers[i] for i in ids if i in markers)},
                sampling_params,
            )
            metadata = extra["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
            framing = len(self._img_start_token_ids) + len(self._img_end_token_ids)
            image_sizes = [
                framing + length
                for (modality, _), length in zip(
                    metadata.item_refs, metadata.output_embedding_lengths
                )
                if modality == "image"
            ]
            # Images first: a video expands to slots of the image feature token.
            # A video is expanded from its frames and takes no size.
            ids = self._expand_image_placeholders_in_token_ids(ids, image_sizes)
            ids, _ = self._expand_video_placeholders_in_token_ids(ids, [], media)
            return ids, extra
        return super().call_with_token_ids(inputs, sampling_params)

    @torch.inference_mode()
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        # Each `_process_*` helper below returns the *expanded prompt string*
        # (not tokenized ids) so mixed-modality requests can chain image →
        # video → audio expansions on one running prompt and tokenize once
        # at the end. Single-modality requests take the same path (one
        # expansion → tokenize), so single-modality behavior is unchanged.
        text_prompt, mm_data = inputs.get("prompt"), inputs.get("multi_modal_data", {})
        self._reject_mixed_evs(mm_data)
        images = mm_data.get("image", None)
        videos = mm_data.get("video", None)
        audios = mm_data.get("audio", None)

        if getattr(self, "_mm_encoder_only", False):
            if audios is not None:
                raise ValueError(
                    "NemotronHMultimodalEncoder currently supports image/video inputs, not audio."
                )
            if (
                videos is not None
                and self._audio_extractor is not None
                and any(getattr(v, "audio", None) is not None for v in videos)
            ):
                raise ValueError(
                    "NemotronHMultimodalEncoder does not yet encode audio extracted from video."
                )

        multimodal_data: Dict[str, Any] = {}
        extra: ExtraProcessedInputs = {"multimodal_data": multimodal_data}
        output_lengths = {}
        prompt = text_prompt

        if images is not None:
            if self.dynamic_tiler is not None:
                image_data, prompt = self._process_images_dynamic(
                    images, prompt, inputs.get("prompt_token_ids")
                )
                output_lengths["image"] = image_data["num_tokens_per_image"]
            else:
                processed_images, prompt = self._process_images(images, prompt)
                output_lengths["image"] = (
                    processed_images["num_patches"] * self.num_image_token
                ).tolist()
                image_data = {
                    "pixel_values": processed_images["pixel_values"].to(self.dtype),
                    "num_patches": processed_images["num_patches"].sum(dim=0, keepdim=True),
                }
            image_data["video_size"] = None
            multimodal_data["image"] = image_data

        if videos is not None:
            video_frames, video_metadatas, video_audios = (
                [v.frames for v in videos],
                [v.metadata for v in videos],
                [getattr(v, "audio", None) for v in videos],
            )
            processed_images = self._process_videos_frames(video_frames)
            num_tokens_per_frame_lst = self._compute_token_numbers_per_video(
                processed_images["video_size"]
            )
            frame_separators_lst = self._get_frame_separators(
                processed_images["video_size"], video_metadatas
            )
            prompt, audio_data = self._extract_audio_from_video(prompt, video_audios)
            split_prompt = prompt.split(self.video_context_token)
            if len(split_prompt) - 1 != len(video_frames):
                raise ValueError(
                    f"Number of {self.video_context_token} tokens ({len(split_prompt) - 1})"
                    f"doesn't match the number of videos ({len(video_frames)})"
                )
            prompt, evs_ids = self._process_video_prompts(
                split_prompt, num_tokens_per_frame_lst, frame_separators_lst
            )
            pv = processed_images["pixel_values"]
            video_data = {
                "pixel_values": [v.to(self.dtype) for v in pv]
                if isinstance(pv, list)
                else pv.to(self.dtype),
                "num_patches": processed_images["num_patches"].sum(dim=0, keepdim=True),
                "video_size": processed_images["video_size"],
                "evs_ids": evs_ids,
            }
            output_lengths["video"] = [sum(counts) for counts in num_tokens_per_frame_lst]
            if audio_data is not None:
                audio_lengths = audio_data["audio_output_lengths"].split(
                    audio_data["audio_num_clips"].tolist()
                )
                streams = iter(audio_lengths)
                for i, stream in enumerate(video_audios):
                    if stream is not None:
                        output_lengths["video"][i] += int(next(streams).sum())
                video_data["audio"] = audio_data
            if evs_ids is not None and images is None and audios is None:
                # The prompt holds one framed part per pair of frame label and slot
                # count. Each part is a run that ends at its closing token; the
                # sound of a video follows its last part and ends that run.
                framing = len(self._img_start_token_ids) + len(self._img_end_token_ids)
                runs = [
                    [framing + count for _, count in zip(labels, counts)]
                    for labels, counts in zip(frame_separators_lst, num_tokens_per_frame_lst)
                ]
                for run, counts, slots, stream in zip(
                    runs, num_tokens_per_frame_lst, output_lengths["video"], video_audios
                ):
                    # A video without a frame label wrote no part and is not placed.
                    if run and audio_data is not None and stream is not None:
                        run[-1] += 1 + slots - sum(counts) + 1
                extra["multimodal_item_run_cu_offsets"] = list(
                    accumulate(map(len, runs), initial=0)
                )
                extra["multimodal_run_lengths"] = [size for run in runs for size in run]
            multimodal_data["video"] = video_data

        if audios is not None:
            audio_data, prompt = self._process_audio(prompt, audios)
            output_lengths["audio"] = [
                int(lengths.sum())
                for lengths in audio_data["audio_output_lengths"].split(
                    audio_data["audio_num_clips"].tolist()
                )
            ]
            multimodal_data["audio"] = audio_data

        encoder = self.tokenizer if self._media_encoder is None else self._media_encoder
        input_ids = _tokenize_text(
            encoder.encode, prompt, add_special_tokens=False, return_tensors="pt"
        )
        if not multimodal_data:
            return input_ids[0].to(torch.int32).tolist(), {}

        # Legacy `modality_type` disambiguates the single-modality bucket for
        # code paths (EVS merge, encoder-only EPD) that predate the mixin's
        # per-modality dispatch. Mixed requests use the item metadata instead.
        modalities = [m for m in ("image", "video", "audio") if m in multimodal_data]
        if len(modalities) == 1:
            m = modalities[0]
            multimodal_data["modality_type"] = m
            if self.video_pruning_rate > 0 and m != "video":
                multimodal_data[m]["evs_ids"] = input_ids[0].to(torch.int32)
        manifest = inputs.get("mm_item_order")
        if len(modalities) > 1:
            # The markers give the prompt order. The wrapper checks the
            # caller's item order against it.
            refs = self._prompt_item_refs(text_prompt, mm_data)
        elif manifest and not (videos is not None and self.video_pruning_rate > 0):
            refs = [(entry["modality"], entry["index"]) for entry in manifest]
        else:
            # EVS rewrites the prompt with per-tubelet counts in video payload order.
            refs = [(modalities[0], i) for i in range(len(output_lengths[modalities[0]]))]
        if refs:
            multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
                refs, output_embedding_lengths=[output_lengths[m][i] for m, i in refs]
            )
        return input_ids[0].to(torch.int32).tolist(), extra

    def build_disagg_prefill_multimodal_inputs(
        self,
        inputs: Union[TextPrompt, TokensPrompt],
        mm_handles: List[Dict[str, Any]],
        *,
        mm_hashes: list[list[int]] | None = None,
    ) -> tuple[list[int], MultimodalParams]:
        text_prompt = inputs.get("prompt")
        prompt_token_ids = inputs.get("prompt_token_ids")
        if prompt_token_ids is None and not text_prompt:
            raise ValueError("Either prompt_token_ids or text prompt is required")
        if not isinstance(mm_handles, list):
            raise TypeError("mm_handles must be a list")

        mm_data = inputs.get("multi_modal_data") or {}
        if not mm_data:
            raise ValueError("multi_modal_data is required for Nemotron H multimodal handoff")
        modalities = [name for name, value in mm_data.items() if value is not None]
        if len(modalities) != 1:
            raise ValueError(
                "Nemotron H multimodal handoff supports exactly one modality per request"
            )
        if modalities[0] == "audio":
            raise NotImplementedError(
                "Nemotron H multimodal handoff does not support audio-only inputs"
            )

        media = mm_data[modalities[0]]
        item_count = len(media) if isinstance(media, list) else 1
        if item_count != len(mm_handles):
            raise RuntimeError(f"Expected {item_count} multimodal handles, got {len(mm_handles)}.")

        expected_hidden_size = self.config.llm_config.hidden_size
        multimodal_embedding_lengths: List[int] = []
        for i, mm_handle in enumerate(mm_handles):
            tensor_size = mm_handle["tensor_size"]
            if len(tensor_size) != 2:
                raise RuntimeError(
                    f"Expected multimodal embedding {i} to be rank 2, got tensor_size={tensor_size}."
                )
            if tensor_size[1] != expected_hidden_size:
                raise RuntimeError(
                    f"Expected multimodal embedding {i} to have hidden size "
                    f"{expected_hidden_size}, got {tensor_size[1]}."
                )
            multimodal_embedding_lengths.append(tensor_size[0])

        if prompt_token_ids is None:
            prompt_token_ids = self.tokenizer.encode(text_prompt, add_special_tokens=False)
        prompt_token_ids = list(prompt_token_ids)

        # Image expansion includes the start/end markers. Video expansion
        # already emits the actual per-tubelet sequences from the input.
        framing = len(self._img_start_token_ids) + len(self._img_end_token_ids)
        num_mm_tokens = [length + framing for length in multimodal_embedding_lengths]
        expanded_ids, updates = self.expand_prompt_token_ids_for_mm(
            prompt_token_ids,
            num_mm_tokens,
            hf_processor_mm_kwargs=inputs.get("mm_processor_kwargs"),
            mm_data=mm_data,
        )

        item_run_cu_offsets = run_lengths = None
        if modalities[0] == "video":
            retained_counts = [
                handle.get("metadata", {}).get("retained_token_counts") for handle in mm_handles
            ]
            if self.video_pruning_rate > 0:
                videos = mm_data["video"]
                if not isinstance(videos, list):
                    videos = [videos]
                counts = []
                for video, item_counts, embedding_length in zip(
                    videos, retained_counts, multimodal_embedding_lengths, strict=True
                ):
                    frames = getattr(video, "frames", video)
                    num_tubelets = math.ceil(len(frames) / self.video_temporal_patch_size)
                    if (
                        not isinstance(item_counts, list)
                        or len(item_counts) != num_tubelets
                        or any(type(count) is not int or count < 0 for count in item_counts)
                        or sum(item_counts) != embedding_length
                    ):
                        raise ValueError(
                            "EVS handoff requires non-negative retained_token_counts per tubelet "
                            "whose sum matches the embedding length."
                        )
                    counts.extend(item_counts)
                if updates is None or "video" not in updates:
                    raise ValueError("EVS handoff requires the video placeholder layout.")
                item_run_cu_offsets = list(accumulate(map(len, retained_counts), initial=0))
                # Each tubelet is a run that ends at its closing token.
                run_lengths = [framing + count for count in counts]
                evs_ids = updates["video"]["evs_ids"].tolist()
                if evs_ids.count(self.video_context_token_id) != len(counts):
                    raise ValueError(
                        "EVS handoff tubelet counts do not match the video placeholders."
                    )
                expanded_ids = []
                count_iter = iter(counts)
                for token_id in evs_ids:
                    if token_id == self.video_context_token_id:
                        expanded_ids.extend([self.img_context_token_id] * next(count_iter))
                    else:
                        expanded_ids.append(token_id)
            elif any(counts is not None for counts in retained_counts):
                raise ValueError("EVS must be enabled on both encoder and prefill workers.")

        metadata = MultimodalItemMetadata(
            [(modalities[0], i) for i in range(len(mm_handles))],
            output_embedding_lengths=multimodal_embedding_lengths,
        )
        spans = self.find_mm_item_positions(
            expanded_ids,
            metadata.item_refs,
            metadata,
            item_run_cu_offsets=item_run_cu_offsets,
            run_lengths=run_lengths,
        )
        if spans is None:
            raise RuntimeError(
                f"Cannot match {expanded_ids.count(self.img_context_token_id)} prompt image/video "
                f"embedding slots to per-handle embedding lengths {multimodal_embedding_lengths}."
            )
        _, layout = spans
        return expanded_ids, MultimodalParams.from_embeddings(
            mm_handles,
            metadata,
            multimodal_hashes=mm_hashes,
            multimodal_lengths=layout.multimodal_lengths,
            multimodal_positions=layout.multimodal_positions,
            multimodal_item_run_cu_offsets=layout.multimodal_item_run_cu_offsets,
            multimodal_run_positions=layout.multimodal_run_positions,
            multimodal_run_lengths=layout.multimodal_run_lengths,
            special_token_offsets=layout.special_token_offsets,
        )

    def _prepare_audio_features(
        self,
        text: str,
        audios: List[Union[np.ndarray, Tuple[np.ndarray, int]]],
    ) -> Tuple[str, dict]:
        """Resample audios, expand placeholder tokens, and extract mel-spectrogram features.

        Returns the expanded text prompt and an audio data dict.
        """
        extractor = self._audio_extractor
        target_sr = extractor.sampling_rate
        audios = self._resample_audios(audios, target_sr)

        expanded_text = self._expand_audio_placeholders(text, audios, extractor)

        audio_inputs = extractor(audios)
        return expanded_text, audio_inputs

    def _process_audio(
        self,
        text: str,
        audios: List[Union[np.ndarray, Tuple[np.ndarray, int]]],
    ) -> Tuple[Dict[str, torch.Tensor], str]:
        if self._audio_extractor is None:
            raise ValueError(
                "Audio inputs were passed in, but no audio preprocessing was configured "
                "due to the absence of a `sound_config` in the model config."
            )
        expanded_text, audio_inputs = self._prepare_audio_features(text, audios)
        return audio_inputs, expanded_text

    def _extract_audio_from_video(
        self,
        text_prompt: str,
        video_audios: List[Optional[AudioData]],
    ) -> Tuple[str, Optional[dict]]:
        """Extract structured video audio streams and prepare audio features.

        Injects audio placeholder tokens after each video that carries an audio stream, resamples
        audio to the extractor's target sample rate, expands placeholder tokens, and computes
        mel-spectrogram features.

        Returns the (possibly modified) text prompt and an audio data dict (or
        `None` when no audio is present).
        """
        has_audio = [audio is not None for audio in video_audios]
        audio_from_video = [
            (audio.samples, audio.sample_rate) for audio in video_audios if audio is not None
        ]

        if not audio_from_video or self._audio_extractor is None:
            return text_prompt, None

        # Inject <so_embedding> after each <video> that has audio.
        # Split on <video> and rebuild so each placeholder lands after the
        # correct video, not all after the first one.
        parts = text_prompt.split(self.video_context_token)
        if len(parts) - 1 != len(video_audios):
            raise ValueError(
                f"Number of {self.video_context_token} tokens ({len(parts) - 1}) "
                f"doesn't match the number of videos ({len(video_audios)})"
            )
        rebuilt = [parts[0]]
        for i, part in enumerate(parts[1:]):
            rebuilt.append(self.video_context_token)
            if has_audio[i]:
                rebuilt.append(self._sound_context_token)
            rebuilt.append(part)
        text_prompt = "".join(rebuilt)

        text_prompt, audio_data = self._prepare_audio_features(text_prompt, audio_from_video)
        audio_data["has_audio"] = has_audio
        return text_prompt, audio_data

    def _expand_audio_placeholders(
        self,
        text: str,
        audios: List[np.ndarray],
        extractor: "ParakeetExtractor",
    ) -> str:
        """Replace each unexpanded audio placeholder token with the
        `<so_start>...<so_end>` sequence.

        The counter is state-aware: `<so_embedding>` tokens inside an
        existing `<so_start>...<so_end>` block are ignored, so a mixed
        request that has both video-embedded audio and standalone audio
        parts does not double-count already-expanded blocks from a prior
        `_expand_audio_placeholders` call.
        """
        delimiter_re = re.compile(
            f"({re.escape(self._sound_start)}"
            f"|{re.escape(self._sound_end)}"
            f"|{re.escape(self._sound_context_token)})"
        )
        parts = [x for x in delimiter_re.split(text) if x]

        # Count unexpanded `<so_embedding>` tokens (those outside any
        # `<so_start>...<so_end>` block) so the check matches the audios
        # this call is responsible for.
        in_block = False
        token_count = 0
        for part in parts:
            if part == self._sound_start:
                in_block = True
            elif part == self._sound_end:
                in_block = False
            elif part == self._sound_context_token and not in_block:
                token_count += 1
        if token_count != len(audios):
            raise ValueError(
                "Number of audio tokens in text does not match the number "
                f"of audios (tokens={token_count}, audios={len(audios)})."
            )

        in_block = False
        audio_idx = 0
        for idx, part in enumerate(parts):
            if part == self._sound_start:
                in_block = True
            elif part == self._sound_end:
                in_block = False
            elif part == self._sound_context_token and not in_block:
                audio = audios[audio_idx]
                num_tokens = extractor.audio_token_count(len(audio))
                parts[idx] = (
                    f"{self._sound_start}{self._sound_context_token * num_tokens}{self._sound_end}"
                )
                audio_idx += 1
        return "".join(parts)

    def _get_num_tokens_per_audio(
        self,
        *,
        audio: Union[np.ndarray, Tuple[np.ndarray, int]],
        **kwargs,
    ) -> int:
        """Return the number of audio feature tokens for a single audio item.

        The count excludes the `<so_start>` and `<so_end>` special tokens.
        The audio is resampled to the extractor's sampling rate when
        provided as a `(np.ndarray, int)` tuple, so the returned count matches
        what `extractor.audio_token_count` would produce in the full path
        (`_process_audio` -> `_resample_audios` -> `_expand_audio_placeholders`).

        Args:
            audio (Union[np.ndarray, Tuple[np.ndarray, int]]): Either raw audio
                samples (assumed to already be at the extractor's sampling
                rate), or a `(samples, sample_rate)` tuple. If the provided
                sample rate differs from the extractor's, the audio is
                resampled before counting tokens.
            **kwargs: Additional processor arguments are ignored.

        Returns:
            int: The number of `<so_embedding>` tokens that a single audio
                item expands to in the prompt, between `<so_start>` and
                `<so_end>`.
        """
        if self._audio_extractor is None:
            raise ValueError(
                "Audio inputs were passed in, but no audio preprocessing was configured "
                "due to the absence of a `sound_config` in the model config."
            )

        extractor = self._audio_extractor
        target_sr = extractor.sampling_rate

        # Unpack (audio_data, sample_rate) tuples and resample if needed.
        if isinstance(audio, tuple):
            audio_data, orig_sr = audio
        else:
            audio_data = audio
            orig_sr = target_sr

        audio_length = len(audio_data)
        if orig_sr != target_sr:
            audio_length = math.ceil(audio_length * (target_sr / orig_sr))

        return extractor.audio_token_count(audio_length)

    @staticmethod
    def _resample_audios(
        audios: List[Union[np.ndarray, Tuple[np.ndarray, int]]],
        target_sr: int,
    ):
        resampled_audios: List[np.ndarray] = []
        for item in audios:
            if isinstance(item, tuple):
                audio_data, orig_sr = item
            else:
                audio_data = item
                orig_sr = target_sr

            if orig_sr != target_sr:
                import librosa

                # We use `fix=True` (even though it's currently the default) to guarantee that the
                # output length matches what we calculate in `_get_num_tokens_per_audio`.
                audio_data = librosa.resample(
                    audio_data, orig_sr=orig_sr, target_sr=target_sr, fix=True
                )
            resampled_audios.append(audio_data)

        return resampled_audios


_NEMOTRON_H_MM_PLACEHOLDER_METADATA = MultimodalPlaceholderMetadata(
    placeholder_map={
        "image": IMAGE_PLACEHOLDER,
        "video": VIDEO_PLACEHOLDER,
        "audio": AUDIO_PLACEHOLDER,
    },
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
    placeholders_separator="\n",
    # The chat template counts modalities and emits `<image>*N + <video>*N +
    # <so_embedding>*N` regardless of chat-part send order (and produces the
    # numbered `<image N><image>` form for multi-image prompts). Declare that
    # ordering so `mm_item_order` reflects the prompt the template actually
    # produces, keeping the framework's `mm_item_order == prompt order`
    # invariant intact for mixed-modality requests.
    prompt_modality_order=("image", "video", "audio"),
)


@support_multimodal_disaggregated
@register_vision_encoder(NemotronHMultimodalEncoder)
@register_auto_model("NemotronH_Nano_Omni_Reasoning_V3")
@register_auto_model("NemotronH_Nano_VL_V2")
# Nemotron 3.5 Super VL: same class, and vision-only (its `sound_config` is
# null) despite the "Omni" in the architecture name.
@register_auto_model("NemotronH_Omni_Reasoning_V3")
@register_input_processor(
    NemotronHMultimodalInputProcessor,
    model_type="NemotronH_Nano_VL_V2",
    placeholder_metadata=_NEMOTRON_H_MM_PLACEHOLDER_METADATA,
)
@register_input_processor(
    NemotronHMultimodalInputProcessor,
    model_type="NemotronH_Nano_Omni_Reasoning_V3",
    placeholder_metadata=_NEMOTRON_H_MM_PLACEHOLDER_METADATA,
)
# `model_type`, not architecture: the Nano checkpoints set both to the same
# string, this one does not.
@register_input_processor(
    NemotronHMultimodalInputProcessor,
    model_type="nemotron_h_omni",
    placeholder_metadata=_NEMOTRON_H_MM_PLACEHOLDER_METADATA,
)
class NemotronHMultimodalModel(MultimodalModelMixin, transformers.PreTrainedModel):
    supported_encoder_attention_backends = {
        "vision": frozenset({"VANILLA", "TRTLLM", "FLASHINFER"}),
        "audio": frozenset(),  # Parakeet uses fixed relative-position SDPA.
    }

    supports_multimodal_breakable_cuda_graph = True
    _supports_flash_attn = True
    lora_owner = DecoderLoraOwner(module_path="language_model")

    @property
    def mamba_metadata_cls(self):
        """The Mamba metadata class of the language model's recurrent layers."""
        return getattr(self.llm, "mamba_metadata_cls", None)

    def __init__(self, model_config: ModelConfig):
        config = model_config.pretrained_config
        super().__init__(config)

        self.model_config = model_config
        llm_model_config = model_config.deepcopy_with_shared_extra_attrs()
        if hasattr(self, "llm"):
            return

        # Vision and sound encoders are constructed lazily in load_weights(),
        # after MetaInitMode has exited, because their HuggingFace-based
        # submodules (RADIO's nn.LayerNorm, HFParakeetEncoder, ...) use
        # deterministic init ops (ones_, zeros_, fill_, .to(dtype=...),
        # .detach()) that raise MetaInitException on meta tensors and would
        # otherwise force the entire model onto the slow fallback path.
        # Vision+sound weights are only ~2GB combined, so allocating them
        # on CPU first is cheap, and the LLM's fast meta-init path is kept
        # intact.
        #
        # Snapshot the multimodal ModelConfig now — self.post_config() below
        # reassigns self.model_config.pretrained_config to the LLM-only
        # NemotronHConfig, which loses vision_config / sound_config / etc.
        self._mm_model_config = copy.deepcopy(model_config)
        self.vision_encoder: Optional[NemotronHVisionEncoder] = None
        self.sound_encoder: ProjectedParakeet | None = None

        llm_model_config.pretrained_config = llm_model_config.pretrained_config.llm_config
        self._update_config_for_quantization(llm_model_config)

        self.llm = AutoModelForCausalLM.from_config(llm_model_config)

        self.vocab_size = llm_model_config.pretrained_config.vocab_size
        self.model_dtype = getattr(config, "torch_dtype", torch.bfloat16)
        self.img_context_token_id = config.img_context_token_id
        self.video_context_token_id = _resolve_video_context_token_id(config)
        self.sound_context_token_id = getattr(config, "sound_context_token_id", None)
        self.post_config()
        # Expose the in-vocab context tokens to the model engine so
        # ``runners.prepare_multimodal_indices`` selects the torch.isin predicate
        # instead of the OOV fallback. Without this, the executor produces
        # empty mm_token_indices (img/sound IDs are < vocab_size), and the
        # propagated indices then trip the count-equality check inside
        # fuse_input_embeds against the encoder-provided rows.
        _mm_token_ids = [self.img_context_token_id]
        if self.sound_context_token_id is not None:
            _mm_token_ids.append(self.sound_context_token_id)
        self.mm_token_ids = torch.tensor(_mm_token_ids, dtype=torch.int32)
        self.is_loaded = True
        # Use config value if explicitly set (EVS enabled), otherwise default to 0.0 (EVS disabled)
        self.video_pruning_rate = (
            model_config.video_pruning_rate if model_config.video_pruning_rate is not None else 0.0
        )

    def load_weights(self, weights):
        # Construct vision/sound encoders here (outside MetaInitMode) so their
        # HF-based submodules allocate regular CPU tensors. Then move them to
        # CUDA since model.to("cuda") in model_loader already ran for the LLM.
        # Use the snapshot of the multimodal ModelConfig taken in __init__ —
        # self.model_config.pretrained_config was overwritten by post_config()
        # to be the LLM-only config and no longer has vision_config /
        # sound_config / force_image_size / etc.
        mm_pretrained = self._mm_model_config.pretrained_config
        # A worker without encoders uses attached embeddings.
        is_multimodal_encoder_worker = not self._mm_model_config.disable_mm_encoder
        if self.vision_encoder is None and is_multimodal_encoder_worker:
            self.vision_encoder = NemotronHVisionEncoder(self._mm_model_config).eval().to("cuda")
        sound_config = getattr(mm_pretrained, "sound_config", None)
        if self.sound_encoder is None and sound_config is not None and is_multimodal_encoder_worker:
            self.sound_encoder = (
                ProjectedParakeet(
                    sound_config,
                    llm_hidden_size=mm_pretrained.llm_config.hidden_size,
                    dtype=getattr(mm_pretrained, "torch_dtype", torch.bfloat16),
                )
                .eval()
                .to("cuda")
            )

        # Load vision encoder weights.
        if self.vision_encoder is not None:
            self.vision_encoder.load_weights(weights)

        # Free vision encoder weights from the dict so the backing mmap pages can be released.
        if hasattr(weights, "mark_consumed"):
            weights.mark_consumed("vision_model")
            weights.mark_consumed("mlp1")
            weights.mark_consumed("vision_projector")

        # Load sound encoder weights.
        if self.sound_encoder is not None:
            self.sound_encoder.load_weights(weights)

        # Free sound encoder weights (whether loaded or not) to allow shard 1 mmap to be released.
        if hasattr(weights, "mark_consumed"):
            weights.mark_consumed("sound_encoder")
            weights.mark_consumed("sound_projection")

        # Load language model weights.
        filtered_weights = {
            k.replace("language_model.", ""): v
            for k, v in weights.items()
            if k.startswith("language_model.")
        }
        weight_mapper = NemotronHHfWeightMapper()
        weight_mapper.init_model_and_config(self.llm, self.model_config)
        self.llm.load_weights(filtered_weights, weight_mapper=weight_mapper)

        # Free LLM weights from the dict to release the backing mmap pages for shards 2-17.
        if hasattr(weights, "mark_consumed"):
            weights.mark_consumed("language_model")

    @property
    def draft_config(self) -> Optional[ModelConfig]:
        return self.llm.draft_config

    @property
    def draft_model(self) -> Optional[torch.nn.Module]:
        return self.llm.draft_model

    def load_draft_weights(
        self, weights: Dict, weight_mapper: Optional[BaseWeightMapper] = None
    ) -> None:
        self.llm.load_draft_weights(weights, weight_mapper=weight_mapper)

    @classmethod
    def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
        # `ModelLoader` reads this hook off the resolved outer model class
        # (this VL wrapper), not the inner decoder, so delegate to keep block
        # reuse opt-in until a Mamba state snapshot policy is configured.
        return NemotronHForCausalLM.get_model_defaults(llm_args)

    @classmethod
    def get_preferred_kv_cache_manager_version(
        cls, pretrained_config: object | None = None
    ) -> Literal["V2"]:
        """Match the NemotronH backbone's hybrid-state preference.

        Resolved off this wrapper, so the preference has to be restated here
        or the backbone's is never consulted. `pretrained_config` is ignored:
        at resolution time it is still the outer multimodal config, whose
        `hybrid_override_pattern` lives one level down under `llm_config`, so
        inspecting it would report a non-hybrid model.
        """
        return NemotronHForCausalLM.get_preferred_kv_cache_manager_version(pretrained_config)

    @classmethod
    def get_preferred_transceiver_runtime(
        cls, pretrained_config: object | None = None
    ) -> Literal["PYTHON"]:
        """Match the NemotronH backbone's Python disaggregated route."""
        return NemotronHForCausalLM.get_preferred_transceiver_runtime(pretrained_config)

    get_recurrent_state_dtype = staticmethod(
        partial(resolve_text_recurrent_state_dtype, text_field="llm_config")
    )

    @staticmethod
    def get_language_model_config(pretrained_config: Any) -> Any:
        """Return the NemotronH language-model config nested under ``llm_config``."""
        return getattr(pretrained_config, "llm_config", None) or pretrained_config

    @staticmethod
    def get_recurrent_state_spec(
        pretrained_config: Any,
        *,
        quant_config: Optional["QuantConfig"] = None,
    ) -> "RecurrentStateSpec":
        """Return the NemotronH backbone's declaration, read from ``llm_config``."""
        llm_config = NemotronHMultimodalModel.get_language_model_config(pretrained_config)
        return NemotronHForCausalLM.get_recurrent_state_spec(llm_config, quant_config=quant_config)

    @staticmethod
    def get_recurrent_kv_cache_manager_cls(pretrained_config: Any) -> type:
        """Return the NemotronH backbone's cache manager class."""
        llm_config = NemotronHMultimodalModel.get_language_model_config(pretrained_config)
        return NemotronHForCausalLM.get_recurrent_kv_cache_manager_cls(llm_config)

    @staticmethod
    def get_mamba_lora_projection_dims(
        pretrained_config: Any,
    ) -> Optional[tuple[int, int]]:
        """Return the NemotronH backbone's global Mamba2 LoRA projection dims."""
        llm_config = NemotronHMultimodalModel.get_language_model_config(pretrained_config)
        return NemotronHForCausalLM.get_mamba_lora_projection_dims(llm_config)

    def post_config(self):
        # use llm.config as config for pytorch model engine
        self.config = self.llm.config
        self.model_config.pretrained_config = self.llm.config

    @classmethod
    def lora_config(cls, model_dir: str) -> LoraConfig:
        """Return the decoder's LoRA target configuration.

        Callers supply adapter paths and capacity through this configuration
        and select adapters with per-prompt LoRARequest objects.
        """
        return NemotronHForCausalLM.lora_config(model_dir)

    def _build_evs_adjusted_context_ids(
        self,
        evs_ids: torch.Tensor,
        modality: str,
        num_tokens_in_video: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build full per-request token IDs after EVS placeholder expansion.

        Args:
            evs_ids: Full per-request token IDs from preprocessing. For video,
                this contains one video placeholder per tubelet before final EVS
                expansion. For image/audio, this is already the final token ID layout.
            modality: Request modality, one of "image", "video", or "audio".
            num_tokens_in_video: Per-tubelet retained image-token counts after
                EVS for video requests. Unused for image/audio requests.

        Returns:
            Full per-request token IDs with video placeholders replaced by the
            post-EVS number of image context tokens.
        """
        if modality in ("image", "audio"):
            return evs_ids
        if modality != "video":
            raise ValueError(f"Unsupported modality for EVS merge: {modality}")

        # evs_ids is a flat 1-D tensor built at token-ID level. Replace each
        # video placeholder with the post-EVS count for the corresponding tubelet.
        request_context_parts = []
        placeholder_mask = evs_ids == self.video_context_token_id
        placeholder_positions = placeholder_mask.nonzero(as_tuple=True)[0]
        image_idx = 0
        prev_end = 0
        for pos in placeholder_positions:
            pos = pos.item()
            if pos > prev_end:
                request_context_parts.append(evs_ids[prev_end:pos])
            request_context_parts.append(
                torch.full(
                    (int(num_tokens_in_video[image_idx]),),
                    fill_value=self.img_context_token_id,
                    dtype=evs_ids.dtype,
                    device=evs_ids.device,
                )
            )
            image_idx += 1
            prev_end = pos + 1
        if prev_end < len(evs_ids):
            request_context_parts.append(evs_ids[prev_end:])
        return torch.cat(request_context_parts, dim=0)

    def _refresh_evs_runtime_and_slice_context_ids(
        self,
        context_ids: torch.Tensor,
        multimodal_param: MultimodalParams,
    ) -> torch.Tensor:
        """Refresh runtime MM counters and slice to the current context chunk.

        Args:
            context_ids: Full per-request token IDs after EVS adjustment.
            multimodal_param: Per-request multimodal parameters. When
                `multimodal_runtime` is present, its MM-token counters are
                updated from `context_ids`.

        Returns:
            `context_ids` narrowed to the current context chunk when runtime
            metadata is present; otherwise the original `context_ids`.
        """
        runtime = multimodal_param.multimodal_runtime
        if runtime is None:
            return context_ids
        if runtime.chunk_end_pos > context_ids.shape[0]:
            raise ValueError(
                "EVS context chunk end position "
                f"({runtime.chunk_end_pos}) exceeds full context "
                f"length ({context_ids.shape[0]})."
            )

        embed_mask = context_ids == self.img_context_token_id
        sound_context_token_id = getattr(self, "sound_context_token_id", None)
        if sound_context_token_id is not None:
            embed_mask = torch.logical_or(embed_mask, context_ids == sound_context_token_id)
        embed_mask_cumsum = embed_mask.cumsum(0, dtype=torch.int64)
        runtime.num_cached_mm_tokens = (
            int(embed_mask_cumsum[runtime.past_seen_token_num - 1])
            if runtime.past_seen_token_num > 0
            else 0
        )
        runtime.num_mm_tokens_in_chunk = (
            int(embed_mask_cumsum[runtime.chunk_end_pos - 1]) - runtime.num_cached_mm_tokens
            if runtime.chunk_end_pos > 0
            else 0
        )
        runtime.total_embeds_in_request = int(embed_mask_cumsum[-1])
        return context_ids[runtime.past_seen_token_num : runtime.chunk_end_pos]

    def _check_encoders_exist(self, raw_ctx_params: List[MultimodalParams]) -> None:
        """Check encoders needed by raw inputs exist.

        Raw image/video needs vision encoder; raw audio needs sound encoder.
        Encoder-only EPD worker may have only one. Reject early with clear
        message, not deep encoder failure.
        """
        needs_vision_encoder = any(
            p.multimodal_data.get(m) is not None for p in raw_ctx_params for m in ("image", "video")
        )
        if needs_vision_encoder and self.vision_encoder is None:
            raise ValueError("Raw image/video inputs require a local Nemotron vision encoder.")
        # Sound encoder is also needed for audio nested under a video's
        # `multimodal_data["video"]["audio"]` — the video group interleaves
        # those rows and would silently drop them if the encoder is missing.
        needs_sound_encoder = any(
            p.multimodal_data.get("audio") is not None
            or (p.multimodal_data.get("video") or {}).get("audio") is not None
            for p in raw_ctx_params
        )
        if needs_sound_encoder and self.sound_encoder is None:
            raise ValueError("Raw audio inputs require a local Nemotron sound encoder.")

    @property
    def slices_attached_embeddings(self) -> bool:
        """EVS refreshes raw videos' row counts only in the forward, so with a
        vision encoder a batch must not mix chunk-local attachments with them."""
        return self.video_pruning_rate <= 0 or self.vision_encoder is None

    def merge_evs_mm_embeds(
        self,
        num_tokens_in_videos: List[int],
        multimodal_params: List[MultimodalParams],
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Merge EVS and MM embeds into input_ids.

        Args:
            num_tokens_in_videos: List of number of tokens in videos.
            multimodal_params: List of multimodal parameters. The shape is [num_context_requests, ].
            input_ids: Original dummy input ids. Note: it contains the generation ids when enabling inflight-batching.
                The shape is [num_tokens_context + num_tokens_generation, ].

        Returns:
            Input ids with EVS and MM embeds merged.
        """
        multimodal_data_lst = [
            multimodal_param.multimodal_data for multimodal_param in multimodal_params
        ]
        modalities = [multimodal_data["modality_type"] for multimodal_data in multimodal_data_lst]
        # Skip EVS if there is no video modality.
        if "video" not in modalities:
            return input_ids

        evs_ids_lst = []
        for modality, multimodal_data in zip(modalities, multimodal_data_lst, strict=True):
            if modality not in ("image", "video", "audio"):
                raise ValueError(f"Unsupported modality for EVS merge: {modality}")
            evs_ids = multimodal_data[modality].get("evs_ids")
            if evs_ids is None:
                raise ValueError(
                    f"Missing evs_ids for {modality} modality while merging EVS inputs."
                )
            evs_ids_lst.append(evs_ids)
        # Iterate over batch, replacing video_context_token_id placeholders with
        # the actual per-tubelet img_context_token counts from EVS.
        context_parts = []
        for multimodal_param, evs_ids, modality, num_tokens_in_video in zip(
            multimodal_params, evs_ids_lst, modalities, num_tokens_in_videos, strict=True
        ):
            context_ids = self._build_evs_adjusted_context_ids(
                evs_ids, modality, num_tokens_in_video
            )
            # EVS can redistribute image tokens across tubelets, so refresh
            # runtime counters from the post-EVS layout before slicing embeddings.
            context_ids = self._refresh_evs_runtime_and_slice_context_ids(
                context_ids, multimodal_param
            )
            context_parts.append(context_ids)

        if not context_parts:
            return input_ids

        # Write each request's EVS-adjusted token IDs into its own span of the
        # flattened input_ids. Multimodal context requests are not necessarily a
        # contiguous prefix: text-only context requests carry no multimodal_params
        # (so they never appear here) yet still occupy input_ids, and they may
        # precede or sit between multimodal ones. Each write therefore starts at
        # the request's recorded flattened offset. The merge is length-preserving
        # (the slot was pre-sized to the post-EVS retained count), so every span
        # ends exactly where the next request begins and `input_ids` is never
        # grown. Under chunked prefill, multimodal_runtime narrows each context
        # part to the current chunk so decode ids after it are preserved.
        for multimodal_param, context_part in zip(multimodal_params, context_parts, strict=True):
            start = multimodal_param.input_ids_start_offset
            end = start + context_part.shape[0]
            if not (0 <= start <= end <= input_ids.shape[0]):
                raise ValueError(
                    f"EVS-adjusted context span [{start}, {end}) is invalid for "
                    f"input_ids of length {input_ids.shape[0]} (expected "
                    "0 <= start <= end <= length). This usually means an incorrect "
                    "input_ids_start_offset, or a chunked multimodal request reached "
                    "merge_evs_mm_embeds without multimodal_runtime metadata."
                )
            input_ids[start:end] = context_part.to(device=input_ids.device, dtype=input_ids.dtype)

        return input_ids

    def _encode_audio(self, audio_data_list: List[dict]) -> List[Tuple[torch.Tensor, List[int]]]:
        """Encode a batch of audio feature dicts in a single ``sound_encoder`` call.

        Inputs may have different time dimensions (variable mel-feature
        lengths). They are zero-padded to the max time across the inputs
        and the per-clip ``feature_attention_mask`` is padded to match;
        the encoder uses the mask to keep valid output lengths intact, so
        padded positions don't leak into the kept slice. Returns one
        ``(per_input_embeddings, per_clip_token_counts)`` tuple per input,
        in input order.
        """
        if not audio_data_list:
            return []

        max_time = max(ad["input_audio_features"].shape[1] for ad in audio_data_list)

        padded_features: List[torch.Tensor] = []
        padded_masks: List[torch.Tensor] = []
        clips_per_input: List[int] = []
        valid_output_lens: List[int] = []
        has_output_lengths = all(
            ad.get("audio_output_lengths") is not None for ad in audio_data_list
        )
        for audio_data in audio_data_list:
            features = audio_data["input_audio_features"].to(dtype=self.model_dtype)
            mask = audio_data["feature_attention_mask"]
            if has_output_lengths:
                valid_output_lens.extend(audio_data["audio_output_lengths"].tolist())
            pad_amount = max_time - features.shape[1]
            if pad_amount > 0:
                features = torch.nn.functional.pad(features, (0, 0, 0, pad_amount))
                mask = torch.nn.functional.pad(mask, (0, pad_amount))
            padded_features.append(features)
            padded_masks.append(mask)
            clips_per_input.append(features.shape[0])

        all_features = torch.cat(padded_features, dim=0)
        all_masks = torch.cat(padded_masks, dim=0)

        sound_embeds = self.sound_encoder(all_features, all_masks)

        if not has_output_lengths:
            # Compatibility for feature dicts not built by ParakeetExtractor.
            # Keep one batched readback rather than synchronizing per input.
            valid_output_lens = self.sound_encoder.encoder._get_subsampling_output_length(
                all_masks.sum(dim=1)
            ).tolist()

        per_clip_embeds: List[torch.Tensor] = []
        per_clip_counts: List[int] = []
        for i in range(sound_embeds.shape[0]):
            valid_len = valid_output_lens[i]
            per_clip_embeds.append(sound_embeds[i, :valid_len])
            per_clip_counts.append(valid_len)

        results: List[Tuple[torch.Tensor, List[int]]] = []
        cursor = 0
        for n_clips in clips_per_input:
            input_embeds = torch.cat(per_clip_embeds[cursor : cursor + n_clips], dim=0)
            input_counts = per_clip_counts[cursor : cursor + n_clips]
            results.append((input_embeds, input_counts))
            cursor += n_clips
        return results

    def _interleave_video_audio_embeddings(
        self,
        vision_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        per_clip_audio_counts: List[int],
        has_audio: List[bool],
        audio_num_clips: torch.Tensor,
        video_sizes: List[List[int]],
        evs_num_tokens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Interleave per-video vision and audio embeddings to match input_ids order.

        The vision encoder concatenates all videos' embeddings `[v1_vis, v2_vis, ...]`
        and the audio encoder concatenates all clips `[v1_aud, v2_aud, ...]`.
        `input_ids` expects them interleaved per-video:
        `[v1_vis, v1_aud, v2_vis, v2_aud, ...]`.
        """
        assert len(has_audio) == len(video_sizes), (
            f"has_audio length ({len(has_audio)}) != video_sizes length ({len(video_sizes)})"
        )

        # Get per-video vision token counts.
        vision_enc = self.vision_encoder
        T = vision_enc.video_temporal_patch_size

        per_video_geom = [
            vision_enc._video_tubelet_geometry(vs[0], T, vs[2], vs[3]) for vs in video_sizes
        ]

        if evs_num_tokens is not None:
            # EVS active: evs_num_tokens is a 1-D tensor of per-tubelet retained
            # token counts across all videos. Split by tubelets-per-video and sum.
            tubelets_per_video = [nt for nt, _ in per_video_geom]
            vision_counts = [
                int(chunk.sum().item()) for chunk in torch.split(evs_num_tokens, tubelets_per_video)
            ]
        else:
            # No EVS: deterministic from video_size.
            vision_counts = [
                nt * vs[1] * wh for (nt, wh), vs in zip(per_video_geom, video_sizes, strict=True)
            ]

        # Group per-clip audio counts into per-video audio token counts, since each audio stream
        # may be split into multiple clips by the extractor.
        # `audio_num_clips` tells us how many clips belong to each stream.
        per_video_audio_counts: List[int] = []
        clip_offset = 0
        for num_clips in audio_num_clips.tolist():
            per_video_audio_counts.append(
                sum(per_clip_audio_counts[clip_offset : clip_offset + num_clips])
            )
            clip_offset += num_clips

        # Split and interleave.
        vision_parts = vision_emb.split(vision_counts)
        audio_parts = audio_emb.split(per_video_audio_counts)

        parts: List[torch.Tensor] = []
        audio_idx = 0
        for i, vision_part in enumerate(vision_parts):
            parts.append(vision_part)
            if has_audio[i]:
                parts.append(audio_parts[audio_idx])
                audio_idx += 1

        return torch.cat(parts, dim=0)

    def _vision_view(self, param: MultimodalParams, modality: str) -> MultimodalParams:
        """Wrap one param's image or video bucket in a single-modality view.

        `NemotronHVisionEncoder.forward` bucket-dispatches on the legacy
        `modality_type` key and emits one row block per param, so a
        mixed-modality param has no valid output shape. Each group
        encoder_fn feeds views of its own modality.
        """
        return MultimodalParams(
            multimodal_data={"modality_type": modality, modality: param.multimodal_data[modality]}
        )

    def _encode_image_group(self, multimodal_params: List[MultimodalParams]) -> torch.Tensor:
        """Image group encoder_fn: one `vision_encoder` call over image items."""
        embeds, _ = self.vision_encoder([self._vision_view(p, "image") for p in multimodal_params])
        return torch.cat(embeds, dim=0)

    def _encode_video_group(self, multimodal_params: List[MultimodalParams]) -> torch.Tensor:
        """Video group encoder_fn: one `vision_encoder` call over video items.

        Video-with-embedded-audio (`multimodal_data["video"]["audio"]`) is
        encoded and interleaved per-video here because it shares the
        video item's prompt-token run; standalone audio parts go through
        the audio group. Stashes `num_tokens_in_video` on each video
        param for the EVS post-step.
        """
        video_embeds, video_num_tokens = self.vision_encoder(
            [self._vision_view(p, "video") for p in multimodal_params]
        )
        embedded_audio = [p.multimodal_data["video"].get("audio") for p in multimodal_params]
        audio_outputs = (
            self._encode_audio([a for a in embedded_audio if a is not None])
            if any(embedded_audio) and self.sound_encoder is not None
            else []
        )
        rows: List[torch.Tensor] = []
        audio_cursor = 0
        for i, (p, emb) in enumerate(zip(multimodal_params, video_embeds)):
            nt = video_num_tokens[i] if video_num_tokens is not None else None
            if nt is not None:
                p.multimodal_data["num_tokens_in_video"] = nt
            a = embedded_audio[i]
            if a is not None and self.sound_encoder is not None:
                audio_emb, per_clip_counts = audio_outputs[audio_cursor]
                audio_cursor += 1
                emb = self._interleave_video_audio_embeddings(
                    emb,
                    audio_emb,
                    per_clip_counts,
                    has_audio=a["has_audio"],
                    audio_num_clips=a["audio_num_clips"],
                    video_sizes=p.multimodal_data["video"].get("video_size", []),
                    evs_num_tokens=nt,
                )
            rows.append(emb)
        return torch.cat(rows, dim=0)

    def _encode_audio_group(self, multimodal_params: List[MultimodalParams]) -> torch.Tensor:
        """Audio group encoder_fn: one `sound_encoder` call over standalone audio items."""
        outs = self._encode_audio([p.multimodal_data["audio"] for p in multimodal_params])
        return torch.cat([emb for emb, _ in outs], dim=0)

    @property
    def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:
        # One `EncoderGroup` per underlying encoder call. RADIO cannot
        # batch image + video in a single ViT forward (dynamic-image,
        # fixed-tile, and video-temporal have different preprocessing),
        # so image and video get separate groups even though they share
        # the `vision_encoder` module. `build_batched_input` is trivial
        # because our encoder_fns consume the group-filtered params list
        # directly rather than plain concatenated tensors.
        pack = lambda params: {"multimodal_params": params}  # noqa: E731
        return (
            EncoderGroup(("image",), self._encode_image_group, pack),
            EncoderGroup(("video",), self._encode_video_group, pack),
            EncoderGroup(("audio",), self._encode_audio_group, pack),
        )

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        input_embeds: Optional[torch.Tensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Optional[SpecMetadata] = None,
        resource_manager=None,
        **kwargs,
    ) -> torch.Tensor:
        """
        VLM forward logic with inflight batching support.
        """
        num_context_requests, num_generation_requests = (
            attn_metadata.num_contexts,
            attn_metadata.num_generations,
        )
        logger.debug(
            f"num_context_requests: {num_context_requests}, num_generation_requests: {num_generation_requests}"
        )

        multimodal_params = kwargs.get("multimodal_params", [])
        mm_token_indices = kwargs.get("mm_token_indices")
        text_token_indices = kwargs.get("text_token_indices")
        evs_layout_updated = False
        mm_embedding = []
        if len(multimodal_params) > 0:
            ctx_params = multimodal_params[:num_context_requests]
            raw_ctx_params = [param for param in ctx_params if has_raw_multimodal_payload(param)]
            # Raw image/video/audio tensors: run local encoder.
            if raw_ctx_params:
                self._check_encoders_exist(raw_ctx_params)
                mm_embedding = get_multimodal_embeddings(
                    encoder_forward_fn=self.encode_multimodal_inputs,
                    multimodal_params=ctx_params,
                )
            # E/P prefill: encoder already ran; use attached embeddings.
            else:
                mm_embedding = get_attached_multimodal_embeddings(ctx_params)
            # Adjust input_ids in videos if EVS is applied.
            if self.video_pruning_rate > 0 and raw_ctx_params:
                # `merge_evs_mm_embeds` reads the legacy `modality_type` tag,
                # which the input processor only emits for single-modality
                # requests. Mixed-modality + EVS would additionally need
                # per-item retained-token metadata that the current
                # `evs_ids` layout does not carry. Reject clearly here
                # rather than KeyError deep in the merge.
                if any(
                    p.has_content()
                    and sum(
                        p.multimodal_data.get(m) is not None for m in ("image", "video", "audio")
                    )
                    > 1
                    for p in raw_ctx_params
                ):
                    raise ValueError(
                        "EVS video pruning is not supported for mixed-modality "
                        "requests (image/video/audio in the same prompt)."
                    )
                # Retrieve per-video count stashed by `_encode_vision`.
                num_tokens_in_videos = [
                    param.multimodal_data.get("num_tokens_in_video")
                    for param in raw_ctx_params
                    if param.has_content()
                ]
                input_ids = self.merge_evs_mm_embeds(
                    num_tokens_in_videos,
                    multimodal_params=raw_ctx_params,
                    input_ids=input_ids,
                )
                evs_layout_updated = any(
                    param.multimodal_data.get("modality_type") == "video"
                    for param in raw_ctx_params
                )

            mm_embedding = find_input_mm_embeds(mm_embedding, ctx_params)

        if evs_layout_updated and mm_embedding:
            # EVS rewrites context positions after the executor builds indices.
            # Appended generation and draft tokens remain text positions.
            num_ctx_tokens = attn_metadata.num_ctx_tokens
            text_token_indices, mm_token_indices = filter_mm_token_from_input_ids(
                input_ids[:num_ctx_tokens],
                vocab_size=self.llm.model.embed_tokens.num_embeddings,
                mm_token_ids=self.mm_token_ids,
            )
            if num_ctx_tokens < input_ids.numel():
                generation_indices = torch.arange(
                    num_ctx_tokens,
                    input_ids.numel(),
                    dtype=text_token_indices.dtype,
                    device=input_ids.device,
                )
                text_token_indices = torch.cat([text_token_indices, generation_indices])

        # `fuse_input_embeds` returns input_ids=None whenever it produced fused
        # embeddings, so the MTP drafter downstream would lose the prompt
        # tokens. Keep the pre-fusion ids and hand them over as
        # `orig_input_ids`, which SpecDecOneEngineForCausalLM falls back to.
        raw_input_ids = input_ids
        input_ids, input_embeds = fuse_input_embeds(
            self.llm.model.embed_tokens,
            input_ids,
            mm_embedding,
            mm_token_ids=self.mm_token_ids,
            mm_token_indices=mm_token_indices,
            text_token_indices=text_token_indices,
        )

        output_prob = self.llm.forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=input_embeds,
            return_context_logits=return_context_logits,
            lora_params=kwargs.get("lora_params", None),
            spec_metadata=spec_metadata,
            resource_manager=resource_manager,
            orig_input_ids=raw_input_ids,
        )

        # One-model MTP returns the spec worker's dict (accepted tokens plus the
        # next draft tokens) rather than logits. The engine already branches on
        # that; only this log assumed a tensor.
        if isinstance(output_prob, torch.Tensor):
            logger.debug(f"output shape: {output_prob.shape}")
        return output_prob

    @staticmethod
    def _update_config_for_quantization(llm_model_config: ModelConfig) -> None:
        # Strip the VL wrapper prefix from exclude_modules and
        # quant_config_dict so patterns match the inner LLM's module names
        # (e.g. "language_model.backbone.layers.0.mixer.conv1d" becomes
        # "backbone.layers.0.mixer.conv1d").
        _LM_PREFIX = "language_model."
        if llm_model_config.quant_config.exclude_modules is not None:
            llm_model_config.quant_config.exclude_modules = [
                m[len(_LM_PREFIX) :] if m.startswith(_LM_PREFIX) else m
                for m in llm_model_config.quant_config.exclude_modules
            ]
        if llm_model_config.quant_config_dict is not None:
            # NOTE: without `_frozen` toggling, `ModelConfig` cannot have its attributes
            # modified.
            old_frozen = llm_model_config._frozen
            llm_model_config._frozen = False
            try:
                llm_model_config.quant_config_dict = {
                    k[len(_LM_PREFIX) :] if k.startswith(_LM_PREFIX) else k: v
                    for k, v in llm_model_config.quant_config_dict.items()
                }
            finally:
                llm_model_config._frozen = old_frozen


def _rearrange_img(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    py = x.shape[-2] // patch_size
    px = x.shape[-1] // patch_size
    return einops_rearrange(
        x,
        "c (py yy) (px xx) -> (py px) (c yy xx)",
        py=py,
        yy=patch_size,
        px=px,
        xx=patch_size,
    )
