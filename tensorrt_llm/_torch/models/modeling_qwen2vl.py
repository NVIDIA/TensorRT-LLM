# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import base64
import copy
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Dict, FrozenSet,
                    List, Mapping, Optional, Sequence, Tuple, Union)

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import (AutoProcessor, AutoTokenizer, PretrainedConfig,
                          PreTrainedModel, ProcessorMixin)
from transformers.image_utils import is_scaled_image as _is_scaled_image
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionPatchEmbed, Qwen2_5_VisionTransformerPretrainedModel)
from transformers.models.qwen2_vl.modeling_qwen2_vl import \
    Qwen2VisionTransformerPretrainedModel

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import \
    PredefinedAttentionMask
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import \
    BaseWeightMapper
from tensorrt_llm._torch.models.checkpoints.hf.qwen2vl_weight_mapper import \
    Qwen2VLHfWeightMapper
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalItemMetadata,
    MultimodalItemPartition, MultimodalParams, split_multimodal_embedding_items)
from tensorrt_llm.inputs.multimodal_data import VideoData
from tensorrt_llm.inputs.video import VideoFrameSampler, prepare_video_inputs

from ..._utils import async_tensor_h2d, nvtx_range
from ...inputs import (BaseMultimodalDummyInputsBuilder,
                       BaseMultimodalInputProcessor, ContentFormat,
                       ExtraProcessedInputs, MultimodalPlaceholderMetadata,
                       MultimodalPlaceholderPlacement, TextPrompt,
                       register_input_processor,
                       support_multimodal_disaggregated)
from ...logger import logger
from ...sampling_params import SamplingParams
from ..attention.backends import AttentionMetadata
from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..attention.backends.utils import get_attention_backend
from ..flashinfer_utils import IS_FLASHINFER_AVAILABLE

# Guarded module-level import: `flashinfer_apply_rope_with_cos_sin_cache_inplace`
# is only exported from `custom_ops` when FlashInfer is installed (see
# `_torch/custom_ops/__init__.py`). Unconditional import would break loading
# this module in FlashInfer-less environments; importing inside the guard mirrors
# the pattern used in `custom_ops` itself.
if IS_FLASHINFER_AVAILABLE:
    from ..custom_ops import flashinfer_apply_rope_with_cos_sin_cache_inplace

# Vision RoPE on Qwen2-VL/2.5-VL/3-VL uses head_dim 72/80 which doesn't satisfy
# FlashInfer's "head_size % 64 == 0" precondition. Prefer flash_attn's fused
# Triton rotary kernel when available; SBSA CI images may not package flash_attn.
try:
    from flash_attn.ops.triton.rotary import \
        apply_rotary as _flash_attn_apply_rotary  # type: ignore
except ImportError:
    _flash_attn_apply_rotary = None

from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from transformers.video_utils import VideoMetadata

from ..attention.rotary_embedding import MRotaryEmbedding, RotaryEmbedding
from ..modules.gated_mlp import GatedMLP
from .modeling_auto import AutoModelForCausalLM
from .modeling_multimodal_encoder import MultimodalEncoderMixin
from .modeling_multimodal_encoder import \
    prepare_encoder_attn_metadata as _prepare_qwen_vl_vision_attn_metadata
from .modeling_multimodal_mixin import (EncoderGroup, MultimodalModelMixin,
                                        _encode_per_modality_tower,
                                        _get_per_modality_tower_embeddings,
                                        encode_multimodal_by_groups,
                                        make_multimodal_encoder_model_config)
from .modeling_multimodal_utils import (
    _install_processor_output_validation_filter, _qwen_vision_batch,
    apply_prompt_embeds_overlay, find_input_mm_embeds, fuse_input_embeds,
    get_attached_multimodal_embeddings)
from .modeling_utils import (ModelConfig, QuantConfig, _load_weights_impl,
                             filter_weights, prompt_embeds_unsupported_reason,
                             register_auto_model, register_vision_encoder)

PAD_INDEX = -100  # NOTE: refer to https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_5_vl/modular_qwen2_5_vl.py#L269
# Processed-input key of `second_per_grid_ts` as Python floats, before HF
# rounds them to the default dtype.
_SECONDS_PER_GRID = "_second_per_grid_seconds"

if TYPE_CHECKING:
    from ..pyexecutor.llm_request import LlmRequest


def _qwen_media_rescale(images: list, videos: list) -> Dict[str, bool]:
    """Per modality's kwargs scope, whether one request with these items rescales raw pixels.

    The decision covers all items of a modality together.
    """

    def scaled_arrays(items: list) -> bool:
        # A black image or clip fits in [0, 1] even in a batch of raw pixels.
        return isinstance(items[0], np.ndarray) and all(
            np.issubdtype(item.dtype, np.floating) and _is_scaled_image(item)
            for item in items if isinstance(item, np.ndarray))

    def scaled(first: object, items: list) -> bool:
        # Float tensors, as the media loaders return them, are scaled; byte
        # tensors hold raw pixels.
        if isinstance(first, torch.Tensor):
            return first.is_floating_point()
        return scaled_arrays(items)

    rescale = {}
    if images:
        rescale["images_kwargs"] = not scaled(images[0], images)
    if videos:
        rescale["videos_kwargs"] = not scaled(videos[0][0], videos)
    return rescale


_RESCALE_SCOPES = {"image": "images_kwargs", "video": "videos_kwargs"}


def _scopes_setting_do_rescale(kwargs: Mapping[str, Any]) -> List[str]:
    """The modality dictionaries of `kwargs` that set `do_rescale`."""
    return [
        name for name in _RESCALE_SCOPES.values()
        if "do_rescale" in (kwargs.get(name) or {})
    ]


def _pin_item_do_rescale(kwargs: Dict[str, Any], modality: str,
                         value: bool) -> Dict[str, Any]:
    """The options of a one-item request with `do_rescale` set to `value`.

    The caller's own `do_rescale` for the item's modality wins. HF reads the
    modality's dictionary over the direct option, so the value goes there when
    the caller gives that dictionary. Set directly, it removes the other
    modality's `do_rescale`: HF refuses it next to a direct one, and a
    one-item request has no media of that modality.
    """
    scope = _RESCALE_SCOPES[modality]
    if "do_rescale" in kwargs or scope in _scopes_setting_do_rescale(kwargs):
        return kwargs
    if isinstance(kwargs.get(scope), Mapping):
        return {**kwargs, scope: {**kwargs[scope], "do_rescale": value}}
    pinned = {**kwargs, "do_rescale": value}
    for other in _scopes_setting_do_rescale(kwargs):
        pinned[other] = {
            key: option
            for key, option in kwargs[other].items() if key != "do_rescale"
        }
    return pinned


def _qwen_processor_for_media(processor: ProcessorMixin, kwargs: Dict[str, Any],
                              images: list, videos: list) -> ProcessorMixin:
    """Set per-request rescaling while keeping HF's other options in their original scope."""
    if "do_rescale" in kwargs:
        return processor

    rescale = _qwen_media_rescale(images, videos)
    # HF refuses a direct option that any modality dictionary also sets, even
    # one without media in the request.
    scoped = bool(_scopes_setting_do_rescale(kwargs))
    if (len(set(rescale.values())) < 2 and not rescale.keys() & kwargs.keys()
            and not scoped):
        kwargs["do_rescale"] = next(iter(rescale.values()), True)
        return processor

    local = processor
    for name, value in rescale.items():
        if name in kwargs:
            kwargs[name] = {"do_rescale": value, **kwargs[name]}
            continue
        # Creating a modality dictionary would hide caller options such as
        # frame sampling in Transformers 5.5. Adjust only the component default.
        attr = "image_processor" if name == "images_kwargs" else "video_processor"
        component = getattr(processor, attr)
        if component.do_rescale != value:
            if local is processor:
                local = copy.copy(processor)
            component = copy.copy(component)
            component.do_rescale = value
            setattr(local, attr, component)
    return local


def _prepare_qwen_vl_mrope_config(
    *,
    multimodal_params: List[MultimodalParams],
    num_generation_requests: int,
    position_ids: Optional[torch.Tensor],
    rotary_emb: MRotaryEmbedding,
    mrope_position_deltas_cache: torch.Tensor,
    mrope_rotary_cos_sin_workspace: torch.Tensor,
    mrope_delta_write_seq_slots: Optional[torch.Tensor] = None,
    mrope_delta_read_seq_slots: Optional[torch.Tensor] = None
) -> Dict[str, torch.Tensor]:
    mrope_config: Dict[str, torch.Tensor] = {}

    if mrope_delta_write_seq_slots is not None:
        seq_slots = mrope_delta_write_seq_slots
        num_seq_slots = seq_slots.numel()
        delta_tensors = []
        for multimodal_param in multimodal_params:
            request_mrope_config = multimodal_param.multimodal_data.get(
                'mrope_config', {})
            mrope_position_delta = request_mrope_config.get(
                'mrope_position_deltas')
            if mrope_position_delta is None:
                continue
            delta_tensors.append(mrope_position_delta.reshape(1))
            if len(delta_tensors) == num_seq_slots:
                break
        if len(delta_tensors) != num_seq_slots:
            raise RuntimeError(
                "Missing MRoPE position deltas for seq-slot cache update")
        # `delta_tensors` originate from per-request `multimodal_data` and may
        # be CPU-resident when the owning model's `multimodal_data_device_paths`
        # does not cover `mrope_config.*` (or a path skips the engine's H2D
        # move), while the seq-slot cache and `seq_slots` live on the model
        # device. `index_copy_` requires all tensors on the same device.
        deltas = torch.cat(delta_tensors,
                           dim=0).to(device=mrope_position_deltas_cache.device,
                                     non_blocking=True)
        mrope_position_deltas_cache.index_copy_(0, seq_slots, deltas)

    if position_ids is not None \
            and position_ids.shape[-1] > num_generation_requests:
        cos, sin = rotary_emb.get_cos_sin(position_ids)
        num_packed_values = cos.numel() * 2
        packed = mrope_rotary_cos_sin_workspace[:, :num_packed_values]
        packed_view = packed.view(*cos.shape, 2)
        torch.stack((cos, sin), dim=-1, out=packed_view)
        mrope_config['mrope_rotary_cos_sin'] = packed

    if mrope_delta_read_seq_slots is not None:
        mrope_config[
            'mrope_position_deltas'] = mrope_position_deltas_cache.index_select(
                0, mrope_delta_read_seq_slots).unsqueeze(1)

    return mrope_config


def _pad_qwen_vl_mrope_deltas(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Pad the MRoPE generation deltas of breakable prefill graph inputs.

    `_prepare_qwen_vl_mrope_config` gives one delta per generation request.
    Pad them to the token count so their shape does not depend on the batch.
    Updates and returns `inputs`.
    """
    mrope_config = inputs.get("mrope_config")
    if mrope_config is None or "mrope_rotary_cos_sin" not in mrope_config:
        return inputs
    num_tokens = inputs["inputs_embeds"].shape[0]
    padded_deltas = torch.zeros((num_tokens, 1),
                                dtype=torch.int32,
                                device=inputs["inputs_embeds"].device)
    deltas = mrope_config.get("mrope_position_deltas")
    if deltas is not None:
        if deltas.numel() > num_tokens:
            raise ValueError(
                "MRoPE generation deltas exceed the prefill token count")
        # Generation kernels index deltas from zero, without a context-request offset.
        padded_deltas[:deltas.numel()].copy_(deltas.reshape(-1, 1))
    inputs["mrope_config"] = dict(mrope_config,
                                  mrope_position_deltas=padded_deltas)
    return inputs


# Attached embedding dtypes. Batching concatenates items before casting to the
# model dtype, and float8 does not promote with other dtypes.
_ATTACHED_EMBEDDING_DTYPES = (torch.float16, torch.bfloat16, torch.float32,
                              torch.float64)


@dataclass(frozen=True)
class _AttachedItem:
    """One attached image or video, validated against its prompt placeholder."""

    modality: str
    index: int
    """Position among the given items of this modality."""
    embedding: torch.Tensor
    """Embedding rows in prompt order, shape ``[rows, width]``."""
    grid_thw: Tuple[int, int, int]
    """Pre-merge patch grid ``(t, h, w)``."""
    timing: Dict[str, Any]
    """Resolved video timing (empty for an image)."""

    @property
    def num_rows(self) -> int:
        """Number of embedding rows, which is the number of prompt pads."""
        return int(self.embedding.shape[0])


def _attached_length(value: Any) -> Optional[int]:
    """Length of a list, tuple or tensor, read before converting it."""
    if isinstance(value, torch.Tensor):
        return value.numel()
    if isinstance(value, (list, tuple)):
        return len(value)
    return None


def _as_int_tuple(value: Any,
                  name: str,
                  max_len: Optional[int] = None) -> Tuple[int, ...]:
    """Convert a list, tuple or tensor of integers to a tuple of Python ints."""
    if isinstance(value, torch.Tensor):
        if value.dtype.is_floating_point or value.dtype.is_complex:
            raise ValueError(f"{name} must hold integers, got {value.dtype}")
        if max_len is not None and value.numel() > max_len:
            raise ValueError(
                f"{name} has {value.numel()} entries, at most {max_len}")
        value = value.reshape(-1).tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list, tuple or tensor of integers")
    result = []
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise ValueError(
                f"{name} must hold integers, got {type(entry).__name__}")
        result.append(int(entry))
    return tuple(result)


def _as_float_tuple(value: Any, name: str) -> Tuple[float, ...]:
    """Convert a list, tuple or tensor of numbers to a tuple of finite floats.

    Floating tensors must be float64: a value computed in lower precision can
    print to different digits than the float64 value HF computes.
    """
    if isinstance(value, torch.Tensor):
        if value.dtype.is_complex or (value.dtype.is_floating_point
                                      and value.dtype != torch.float64):
            raise ValueError(
                f"{name} must be float64 or integer, got {value.dtype}; "
                "compute the values in float64 (.double() or .tolist() of a "
                "lower-precision tensor does not restore them)")
        value = value.reshape(-1).tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list, tuple or tensor of numbers")
    result = []
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            raise ValueError(
                f"{name} must hold numbers, got {type(entry).__name__}")
        entry = float(entry)
        if not math.isfinite(entry):
            raise ValueError(f"{name} must hold finite numbers")
        result.append(entry)
    return tuple(result)


def _as_positive_float(value: Any,
                       name: str,
                       allow_zero: bool = False) -> float:
    """Convert a scalar to a finite positive float, or zero if allowed."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {bound}, got {value}")
    return value


def _check_attached_embedding(embedding: Any, name: str) -> torch.Tensor:
    """Check the dense floating rank-2 tensor contract of an attached embedding."""
    if not isinstance(embedding, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(embedding).__name__}")
    if embedding.layout != torch.strided:
        raise ValueError(
            f"{name} must be a dense tensor, got layout {embedding.layout}")
    if embedding.device.type not in ("cpu", "cuda"):
        raise ValueError(
            f"{name} must be on cpu or cuda, got {embedding.device.type}")
    # A broadcast view (stride 0) claims more rows than its storage holds.
    if (embedding.untyped_storage().nbytes()
            < embedding.numel() * embedding.element_size()):
        raise ValueError(f"{name} must not be a self-overlapping view; "
                         "pass a contiguous copy")
    if embedding.dtype not in _ATTACHED_EMBEDDING_DTYPES:
        raise ValueError(
            f"{name} must be a float16, bfloat16, float32 or float64 tensor, "
            f"got {embedding.dtype}")
    if embedding.dim() != 2:
        raise ValueError(
            f"{name} must be rank 2, got shape {tuple(embedding.shape)}")
    if embedding.shape[0] <= 0 or embedding.shape[1] <= 0:
        raise ValueError(
            f"{name} must be non-empty, got shape {tuple(embedding.shape)}")
    return embedding


class Qwen2VLInputProcessorBase(BaseMultimodalInputProcessor,
                                BaseMultimodalDummyInputsBuilder):

    supports_tokenization_cache = True

    # The checkpoint's HF sampler. Qwen2-VL and Qwen2.5-VL checkpoints leave
    # sampling off; the Qwen3-VL family and EXAONE 4.5 inherit this rule.
    video_frame_sampler = VideoFrameSampler()

    # Carries each video's timing from `_package_processed_inputs` to
    # `get_mm_item_metadata`, which emits it next to the grid.
    _VIDEO_TIMING_STASH: ClassVar[str] = "_video_embedding_timing"

    def item_processor_kwargs(
        self, multi_modal_data: Mapping[str, Sequence[Any]],
        mm_processor_kwargs: Optional[Mapping[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Pin `do_rescale` on each item that alone rescales unlike all items together."""
        per_item = super().item_processor_kwargs(multi_modal_data,
                                                 mm_processor_kwargs)
        together = self._media_rescale(multi_modal_data)
        for modality, options in per_item.items():
            if modality not in together:
                continue
            for index, item in enumerate(multi_modal_data[modality]):
                alone = self._media_rescale({modality: [item]})
                if alone.get(modality) != together[modality]:
                    options[index] = _pin_item_do_rescale(
                        options[index], modality, together[modality])
        return per_item

    def _media_rescale(self, multi_modal_data: Mapping[str,
                                                       Any]) -> Dict[str, bool]:
        """Per modality, the `do_rescale` one request with these items uses."""
        videos = [
            video.frames if isinstance(video, VideoData) else video
            for video in multi_modal_data.get("video") or []
        ]
        decided = _qwen_media_rescale(list(multi_modal_data.get("image") or []),
                                      videos)
        return {
            modality: decided[scope]
            for modality, scope in (("image", "images_kwargs"),
                                    ("video", "videos_kwargs"))
            if scope in decided
        }

    def _video_embedding_timing(
            self, processed: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Per video, the timing metadata that attaching its rows needs.

        Qwen2.5-VL scales the mRoPE time axis by `second_per_grid_ts`.
        """
        # Unrounded, so an LLM under another default dtype rounds them as its
        # own raw request does.
        seconds = processed.get(_SECONDS_PER_GRID,
                                processed.get("second_per_grid_ts"))
        if seconds is None:
            return [{} for _ in processed["video_grid_thw"]]
        return [{"second_per_grid_ts": float(value)} for value in seconds]

    def export_decode_state(
            self, multimodal_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        config = multimodal_data.get("mrope_config")
        if config is None:
            return None
        return {
            "mrope_config": {
                name: {
                    "shape":
                    list(config[name].shape),
                    "data":
                    base64.b64encode(config[name].detach().cpu().numpy().astype(
                        "<i8").tobytes()).decode("ascii"),
                }
                for name in ("mrope_position_ids", "mrope_position_deltas")
            }
        }

    def restore_decode_state(
            self,
            state: Dict[str, Any],
            prompt_length: int,
            max_length: Optional[int] = None) -> Dict[str, Any]:
        if set(state) != {"mrope_config"}:
            raise ValueError("invalid Qwen decode state")
        config = state["mrope_config"]
        if not isinstance(config, dict) or set(config) != {
                "mrope_position_ids", "mrope_position_deltas"
        }:
            raise ValueError("invalid Qwen mRoPE fields")
        arrays = {}

        for name, value in config.items():
            expected_shape = (
                3, 1, prompt_length) if name == "mrope_position_ids" else (1, 1)
            if not isinstance(value, dict) or set(value) != {"shape", "data"}:
                raise ValueError(f"invalid Qwen {name} descriptor")
            shape = value["shape"]
            if (not isinstance(shape, list)
                    or any(type(size) not in (int, float) for size in shape)
                    or shape != list(expected_shape)):
                raise ValueError(f"invalid Qwen {name} shape")
            expected_bytes = math.prod(expected_shape) * 8
            encoded = value["data"]
            if (not isinstance(encoded, str)
                    or len(encoded) > ((expected_bytes + 2) // 3) * 4):
                raise ValueError(f"invalid Qwen {name} encoded length")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"invalid Qwen {name} encoding") from error
            if len(raw) != expected_bytes:
                raise ValueError(f"invalid Qwen {name} byte length")
            array = np.frombuffer(raw, dtype="<i8").astype(
                np.int64).reshape(expected_shape)
            arrays[name] = array
        text_config = getattr(self.config, "text_config", self.config)
        max_positions = getattr(text_config, "max_position_embeddings", None)
        if type(max_positions) is not int or not 0 < max_positions <= 2**31:
            raise ValueError("invalid Qwen mRoPE model position bound")
        if max_length is None:
            max_length = max_positions
        if prompt_length <= 0 or max_length < prompt_length:
            raise ValueError("invalid Qwen mRoPE prompt length")
        positions = arrays["mrope_position_ids"]
        if np.any(positions < 0) or np.any(positions >= max_positions):
            raise ValueError("Qwen mRoPE positions exceed model bounds")
        delta = int(arrays["mrope_position_deltas"][0, 0])
        # This bounds the first decode position, prompt_length + delta, by the
        # table size. The tensors stay on the host, so admission caps decoding
        # at the end of the table as for aggregated requests.
        if delta != int(positions.max()) + 1 - prompt_length:
            raise ValueError("inconsistent Qwen mRoPE position delta")
        arrays["mrope_position_deltas"] = arrays[
            "mrope_position_deltas"].astype(np.int32)
        return {
            "mrope_config": {
                name: torch.from_numpy(array)
                for name, array in arrays.items()
            }
        }

    def __init__(self,
                 model_path: str,
                 config: PretrainedConfig,
                 tokenizer: AutoTokenizer,
                 trust_remote_code: bool = True,
                 enable_tokenization_cache: bool = False,
                 **kwargs):
        _install_processor_output_validation_filter()
        super().__init__(model_path=model_path,
                         config=config,
                         tokenizer=tokenizer,
                         trust_remote_code=trust_remote_code,
                         **kwargs)
        self._dtype = self._config.torch_dtype
        self._tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code)
        # The text-only path tokenizes with special tokens and the cache
        # without, so their ids match only for a tokenizer that adds none.
        self._init_tokenization_cache(
            enable_tokenization_cache
            and self._tokenizer.num_special_tokens_to_add() == 0,
            self._tokenizer)
        self._model_path = model_path
        self._processor = AutoProcessor.from_pretrained(
            model_path,
            use_fast=self.use_fast,
            trust_remote_code=trust_remote_code)

        # temporal patch size for video frames
        self.temporal_patch_size = getattr(self.config.vision_config,
                                           'temporal_patch_size', 1)

    def get_vocab_size(self) -> int:
        """Return the vocab size of the model."""
        return self.config.text_config.vocab_size

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> AutoTokenizer:
        return self._tokenizer

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def processor(self) -> AutoProcessor:
        return self._processor

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def _build_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
    ) -> Optional[MultimodalItemMetadata]:
        """Return prompt-ordered Qwen vision items and pre-merger costs."""
        grids_by_modality: Dict[str, torch.Tensor] = {}
        for modality, grid_key in (("image", "image_grid_thw"),
                                   ("video", "video_grid_thw")):
            modality_data = multimodal_data.get(modality)
            if isinstance(modality_data,
                          dict) and modality_data.get(grid_key) is not None:
                grids_by_modality[modality] = modality_data[grid_key]
        if not grids_by_modality:
            return None

        # Qwen2.5's fixed attention metadata is sized from the live
        # processor's startup geometry. Validate the processed grids against
        # that same contract before the request reaches the scheduler. This
        # also covers request-local processor overrides (for example,
        # ``min_pixels`` or ``do_resize=False``) without trying to infer their
        # effect from the raw kwargs.
        if getattr(self.config.vision_config, "window_size", None) is not None:
            self._validate_encoder_attention_geometry(grids_by_modality)

        config = self.config
        image_token_id = int(config.image_token_id)
        video_token_id = int(config.video_token_id)
        vision_start_token_id = int(config.vision_start_token_id)
        vision_end_token_id = int(config.vision_end_token_id)

        # Bounded `list.index` scans run at C speed, unlike a per-token
        # Python loop over the full prompt.
        modalities: List[str] = []
        search_start = 0
        prompt_length = len(prompt_token_ids)
        while search_start < prompt_length:
            try:
                item_start = prompt_token_ids.index(vision_start_token_id,
                                                    search_start)
            except ValueError:
                break
            try:
                item_end = prompt_token_ids.index(vision_end_token_id,
                                                  item_start + 1)
            except ValueError as error:
                raise ValueError(
                    "Unclosed Qwen vision span in prompt token IDs") from error

            image_pos = None
            video_pos = None
            try:
                image_pos = prompt_token_ids.index(image_token_id,
                                                   item_start + 1, item_end)
            except ValueError:
                pass
            try:
                video_pos = prompt_token_ids.index(video_token_id,
                                                   item_start + 1, item_end)
            except ValueError:
                pass

            if image_pos is not None and video_pos is not None:
                raise ValueError(
                    "Qwen vision span contains both image and video tokens")
            if image_pos is not None:
                modalities.append("image")
            elif video_pos is not None:
                modalities.append("video")
            else:
                raise ValueError(
                    "Qwen vision span contains no image or video token")

            search_start = item_end + 1

        video_grids = grids_by_modality.get("video")
        num_video_spans = modalities.count("video")
        video_spans_per_item: List[int] = []
        if video_grids is not None:
            if num_video_spans == len(video_grids):
                video_spans_per_item = [1] * len(video_grids)
            else:
                temporal_spans = [int(grid[0]) for grid in video_grids]
                if num_video_spans != sum(temporal_spans):
                    raise ValueError(
                        "Prompt video spans do not match processed video grids")
                video_spans_per_item = temporal_spans

        canonical_modalities: List[str] = []
        span_idx = 0
        video_idx = 0
        while span_idx < len(modalities):
            modality = modalities[span_idx]
            canonical_modalities.append(modality)
            if modality == "image":
                span_idx += 1
                continue
            if video_idx >= len(video_spans_per_item):
                raise ValueError(
                    "Prompt contains more video items than encoder grids")
            spans = video_spans_per_item[video_idx]
            if modalities[span_idx:span_idx + spans] != ["video"] * spans:
                raise ValueError(
                    "One original video must occupy consecutive prompt spans")
            span_idx += spans
            video_idx += 1
        if video_idx != len(video_spans_per_item):
            raise ValueError(
                "Processed video grids contain items absent from the prompt")

        local_indices = {"image": 0, "video": 0}
        item_refs: List[Tuple[str, int]] = []
        encoder_token_lengths: List[int] = []
        for modality in canonical_modalities:
            local_idx = local_indices[modality]
            grids = grids_by_modality.get(modality)
            if grids is None or local_idx >= len(grids):
                raise ValueError(
                    f"Prompt contains more {modality} items than encoder grids")
            item_refs.append((modality, local_idx))
            encoder_token_lengths.append(
                int(torch.prod(grids[local_idx]).item()))
            local_indices[modality] += 1

        expected_items = sum(len(grids) for grids in grids_by_modality.values())
        if len(item_refs) != expected_items:
            raise ValueError("Prompt multimodal item order does not match "
                             "processed Qwen encoder grids")
        output_embedding_lengths = [
            token_length // self.spatial_merge_unit
            for token_length in encoder_token_lengths
        ]
        if any(length <= 0 for length in output_embedding_lengths):
            raise ValueError(
                "Processed Qwen items must produce positive embedding lengths")
        return MultimodalItemMetadata(
            item_refs=item_refs,
            encoder_token_lengths=encoder_token_lengths,
            output_embedding_lengths=output_embedding_lengths)

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        metadata = (
            self._build_mm_item_metadata(prompt_token_ids, multimodal_data)
            if multimodal_data.get("multimodal_embedding") is None else None)
        if metadata is None:
            metadata = super().get_mm_item_metadata(prompt_token_ids,
                                                    multimodal_data,
                                                    mm_item_order)
        if metadata is not None:
            item_grids = {}
            for modality in ("image", "video"):
                modality_data = multimodal_data.get(modality)
                grid_key = "image_grid_thw" if modality == "image" else "video_grid_thw"
                if isinstance(modality_data,
                              dict) and modality_data.get(grid_key) is not None:
                    metadata.input_partitions[
                        modality] = _qwen_vision_input_partitions(
                            multimodal_data, modality, metadata)
                    item_grids[modality] = [{
                        grid_key: grid
                    } for grid in modality_data[grid_key].tolist()]
            video_timing = multimodal_data.pop(self._VIDEO_TIMING_STASH, None)
            previous = multimodal_data.get("multimodal_embedding_metadata")
            if video_timing is None and previous:
                # A repeated call (multimodal hashing orders mixed items
                # first) keeps the timing the first call emitted.
                video_timing = [{
                    key: value
                    for key, value in item.items() if key != "video_grid_thw"
                } for item in previous if "video_grid_thw" in item]
            if video_timing is not None and "video" in item_grids:
                for grid, timing in zip(item_grids["video"],
                                        video_timing,
                                        strict=True):
                    grid.update(timing)
            if item_grids:
                # Each item's grid and video timing, in prompt order: the
                # metadata `attach_multimodal_embeddings` takes with its rows.
                # The standalone encoder returns it with the item's embedding:
                # a prefill worker that gets the embedding without this
                # encoder's mRoPE positions (for example from an embedding
                # cache) needs it to build them. It is read here, on the host,
                # because that encoder moves the grids to the GPU before its
                # forward.
                multimodal_data["multimodal_embedding_metadata"] = [
                    item_grids[modality][index]
                    for modality, index in metadata.item_refs
                ]
        multimodal_data.pop(self._VIDEO_TIMING_STASH, None)
        return metadata

    # ------------------------------------------------------------------
    # Deterministic dummy-input sizing for multimodal profiling.
    #
    # `_num_vision_tokens` / `get_size_for_max_tokens` are the encoder-
    # side counterpart to the LLM's `max_num_tokens`: they report (and
    # invert) the exact number of attention tokens the vision encoder will
    # process for a given input size. The unit is **pre-merger patches** so
    # that values are directly comparable with ``encoder_max_num_tokens``
    # and ``AttentionMetadata.max_num_tokens``. Callers working in
    # LLM-visible (post-merger) units multiply/divide by
    # ``spatial_merge_unit`` at the boundary.
    # ------------------------------------------------------------------
    @property
    def spatial_merge_unit(self) -> int:
        """Encoder→LLM token ratio. Qwen2/2.5-VL applies a ``merge_size`` × ``merge_size`` spatial merger."""
        merge_size = self.config.vision_config.spatial_merge_size
        return merge_size * merge_size

    def _vision_pixel_bounds(self, modality: str = "image") -> Tuple[int, int]:
        """Return the live processor's pixel bounds for one modality.

        Read ``(min_pixels, max_pixels)`` from the selected HF processor's
        ``size`` config
        (transformers 5.x ``SizeDict`` with ``shortest_edge`` / ``longest_edge``)
        so per-model overrides are honored; falls back to the HF ``smart_resize``
        defaults for images when unavailable. A missing video processor is
        reported separately because it means video profiling is unsupported.
        """
        if modality not in ("image", "video"):
            raise ValueError(f"Unsupported vision modality: {modality}")
        processor = getattr(self, "_processor", None)
        vision_processor = getattr(processor, f"{modality}_processor", None)
        size = getattr(vision_processor, "size", None)
        if size is not None:
            try:
                min_pixels = size["shortest_edge"]
                max_pixels = size["longest_edge"]
                if min_pixels and max_pixels:
                    return int(min_pixels), int(max_pixels)
            except (KeyError, TypeError, ValueError):
                pass
        if modality == "video":
            raise ValueError("The Qwen processor has no video pixel bounds")
        # HF `smart_resize` defaults.
        return 3136, 1003520

    def _num_vision_tokens(
        self,
        *,
        width: int,
        height: int,
        num_frames: int = 1,
    ) -> int:
        """Return the encoder attention tokens (pre-merger) that result from
        an image/video of the given pixel dimensions.

        Defers to HF Qwen-VL's ``smart_resize`` (the exact resize the processor
        applies) so the predicted token count matches what the processor
        actually produces, **including** the ``[min_pixels, max_pixels]``
        clamping that this method's previous inline rounding ignored -- which
        matters because ``get_num_tokens_per_image`` / ``..._video`` use this to
        size real requests, not just the profiling dummy.
        """
        grid_t, grid_h, grid_w = self._grid_thw_for_size(width=width,
                                                         height=height,
                                                         num_frames=num_frames)
        return grid_t * grid_h * grid_w

    def get_num_tokens_per_image(self, *, image, **kwargs) -> int:
        """Prompt-side image token count: the encoder tokens for the image size
        divided by ``spatial_merge_unit`` (the post-merger placeholder count)."""
        if isinstance(image, torch.Tensor):
            image_h, image_w = int(image.shape[-2]), int(image.shape[-1])
        elif isinstance(image, np.ndarray):
            # HWC uint8 from ImageMediaIO's "np" format.
            image_h, image_w = int(image.shape[0]), int(image.shape[1])
        else:
            image_h, image_w = image.height, image.width
        encoder_tokens = self._num_vision_tokens(width=image_w,
                                                 height=image_h,
                                                 num_frames=1)
        return encoder_tokens // self.spatial_merge_unit

    def get_num_tokens_per_video(self,
                                 *,
                                 video,
                                 video_grid_thw=None,
                                 **kwargs) -> int:
        """Count video placeholders from the processed grid when available."""
        if video_grid_thw is not None:
            merge = self.config.vision_config.spatial_merge_size
            t, h, w = video_grid_thw.unbind(-1)
            return int((t * (h // merge) * (w // merge)).sum().item())
        num_frames = len(video)
        first_frame = video[0]
        if isinstance(first_frame, torch.Tensor):
            frame_h = int(first_frame.shape[-2])
            frame_w = int(first_frame.shape[-1])
        elif isinstance(first_frame, np.ndarray):
            # HWC uint8 from VideoMediaIO's "np" format.
            frame_h = int(first_frame.shape[0])
            frame_w = int(first_frame.shape[1])
        else:
            frame_h, frame_w = first_frame.height, first_frame.width
        encoder_tokens = self._num_vision_tokens(width=frame_w,
                                                 height=frame_h,
                                                 num_frames=num_frames)
        return encoder_tokens // self.spatial_merge_unit

    def _grid_thw_for_size(
        self,
        *,
        width: int,
        height: int,
        num_frames: int = 1,
    ) -> Tuple[int, int, int]:
        """``(grid_t, grid_h, grid_w)`` patch-grid dimensions the processor would
        produce for an image/video of the given pixel size, after HF
        ``smart_resize`` (so the ``[min_pixels, max_pixels]`` clamp is honored).
        Shared by :meth:`_num_vision_tokens` and the profiling dummy builder."""
        cfg = self.config.vision_config
        patch_size = cfg.patch_size
        merge_size = cfg.spatial_merge_size
        temporal_patch_size = getattr(cfg, "temporal_patch_size", 1)
        factor = patch_size * merge_size

        min_pixels, max_pixels = self._vision_pixel_bounds()
        resized_h, resized_w = smart_resize(height=height,
                                            width=width,
                                            factor=factor,
                                            min_pixels=min_pixels,
                                            max_pixels=max_pixels)
        grid_h = resized_h // patch_size
        grid_w = resized_w // patch_size

        padded_frames = ((num_frames + temporal_patch_size - 1) //
                         temporal_patch_size) * temporal_patch_size
        grid_t = max(padded_frames // temporal_patch_size, 1)

        return grid_t, grid_h, grid_w

    def get_size_for_max_tokens(
        self,
        *,
        max_tokens: int,
    ) -> Dict[str, int]:
        """Invert ``_num_vision_tokens``: pick the ``(width, height)`` whose
        attention-token count is the largest value ≤ ``max_tokens`` while
        keeping the aspect ratio bounded.

        ``max_tokens`` is in the same unit as ``_num_vision_tokens`` /
        ``encoder_max_num_tokens`` (pre-merger).

        Returns a single-image geometry (``num_frames=1``). Video profiling
        uses the video processor's separate spatial and temporal constraints
        instead of treating this image geometry as modality-independent.
        """
        min_pixels, max_pixels = self._vision_pixel_bounds()
        size = self._size_for_max_tokens(
            max_tokens=max_tokens,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        if size is None:
            # Preserve the historical API: callers get a concrete minimum
            # image geometry and can observe that it exceeds their budget.
            cfg = self.config.vision_config
            unit = cfg.patch_size * cfg.spatial_merge_size
            min_area = max(1, math.ceil(min_pixels / (unit * unit)))
            size = self._size_for_max_tokens(
                max_tokens=min_area * self.spatial_merge_unit,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            if size is None:
                raise ValueError("Qwen vision processor pixel bounds do not "
                                 "contain a valid patch grid")
        return size

    def _size_for_max_tokens(
        self,
        *,
        max_tokens: int,
        min_pixels: int,
        max_pixels: int,
    ) -> Optional[Dict[str, int]]:
        """Largest processor-valid single-frame geometry within a budget."""
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")

        def factor_pair_with_bounded_aspect(
                max_area: int, min_area: int) -> Optional[Tuple[int, int]]:
            for area in range(max_area, min_area - 1, -1):
                for divisor in range(math.isqrt(area), 0, -1):
                    if area % divisor == 0:
                        height, width = divisor, area // divisor
                        if width / height <= 200:
                            return height, width
                        break
            return None

        cfg = self.config.vision_config
        patch_size = cfg.patch_size
        merge_size = cfg.spatial_merge_size
        unit = patch_size * merge_size

        # Pre-merger tokens factor into (grid_h * grid_w) and each grid
        # dimension is ``merge_size`` × the post-merger factor. Searching in
        # post-merger units bounds the inner loop and lets us reuse the
        # familiar near-square factor pair for aspect ratio bounds.
        post_merger_budget = max_tokens // (merge_size * merge_size)
        min_post_merger = max(1, math.ceil(min_pixels / (unit * unit)))
        # A single image can't exceed the processor's ``max_pixels`` -- past
        # that, ``smart_resize`` (in ``_num_vision_tokens``) clamps the image
        # back down, so an uncapped budget would produce a size whose real
        # token count falls short of ``max_tokens``. Cap so the chosen size
        # round-trips exactly (size the worst case by ``max_pixels``).
        max_post_merger = max(max_pixels // (unit * unit), 1)
        post_merger_budget = min(post_merger_budget, max_post_merger)
        if post_merger_budget < min_post_merger:
            return None
        factors = factor_pair_with_bounded_aspect(post_merger_budget,
                                                  min_post_merger)
        if factors is None:
            return None
        h_factor, w_factor = factors

        return {
            "width": unit * w_factor,
            "height": unit * h_factor,
            "num_frames": 1,
        }

    def _get_dummy_grid_for_modality(
        self,
        modality: str,
        max_num_encoder_tokens: Optional[int],
    ) -> Optional[Tuple[int, int, int]]:
        """Return one processor-valid grid under the shared token budget."""
        cfg = self.config.vision_config
        token_budget = max_num_encoder_tokens
        if token_budget is None:
            _, image_max_pixels = self._vision_pixel_bounds()
            token_budget = max(1, image_max_pixels // (cfg.patch_size**2))
        if modality == "image":
            image_size = self.get_size_for_max_tokens(max_tokens=token_budget)
            image_grid = self._grid_thw_for_size(
                width=image_size["width"],
                height=image_size["height"],
            )
            return (image_grid
                    if math.prod(image_grid) <= token_budget else None)
        if modality == "video":
            try:
                min_pixels, max_pixels = self._vision_pixel_bounds("video")
            except ValueError:
                return None

            merge_size = cfg.spatial_merge_size
            unit = cfg.patch_size * merge_size
            min_spatial_tokens = (max(1, math.ceil(min_pixels /
                                                   (unit * unit))) *
                                  merge_size * merge_size)
            max_grid_t = token_budget // min_spatial_tokens
            video_processor = getattr(self.processor, "video_processor", None)
            processor_max_frames = getattr(video_processor, "max_frames", None)
            temporal_patch_size = getattr(cfg, "temporal_patch_size", 1)
            if processor_max_frames is not None:
                max_grid_t = min(
                    max_grid_t,
                    int(processor_max_frames) // temporal_patch_size,
                )

            best_grid: Optional[Tuple[int, int, int]] = None
            best_score = (0, 0)
            for grid_t in range(1, max_grid_t + 1):
                size = self._size_for_max_tokens(
                    max_tokens=token_budget // grid_t,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                )
                if size is None:
                    continue
                grid_h = size["height"] // cfg.patch_size
                grid_w = size["width"] // cfg.patch_size
                spatial_tokens = grid_h * grid_w
                score = (grid_t * spatial_tokens, spatial_tokens)
                if score > best_score:
                    best_grid = (grid_t, grid_h, grid_w)
                    best_score = score
            return best_grid
        raise ValueError(f"Unsupported vision modality: {modality}")

    def get_mm_max_tokens_per_item(
        self,
        max_num_encoder_tokens: Optional[int] = None,
    ) -> Dict[str, int]:
        """Return processor-valid Qwen image/video encoder item sizes."""
        max_tokens_per_item = {}
        for modality in ("image", "video"):
            grid = self._get_dummy_grid_for_modality(modality,
                                                     max_num_encoder_tokens)
            if grid is not None:
                max_tokens_per_item[modality] = math.prod(grid)
        return max_tokens_per_item

    def get_max_mm_encoder_output_embeddings(
            self, max_num_encoder_tokens: int) -> int:
        """Bound post-merger embeddings from one Qwen encoder iteration.

        Every scheduled image or video contributes one output embedding per
        ``spatial_merge_unit`` physical encoder tokens. Item count cannot
        increase the aggregate output beyond the shared encoder-token budget.
        """
        return max_num_encoder_tokens // self.spatial_merge_unit

    def _post_merge_frame_area_bounds(self) -> Tuple[int, int]:
        """Return startup frame-area bounds in merged-grid units.

        Images and videos may use distinct HF processors. Qwen2/2.5 applies
        the pixel clamp independently to every temporal frame, so use the
        least restrictive minimum and greatest maximum across both.
        """
        cfg = self.config.vision_config
        factor = cfg.patch_size * cfg.spatial_merge_size
        pixel_bounds = []
        for processor_name in ("image_processor", "video_processor"):
            processor = getattr(self.processor, processor_name, None)
            size = getattr(processor, "size", None)
            if size is None:
                continue
            try:
                min_pixels = int(size["shortest_edge"])
                max_pixels = int(size["longest_edge"])
            except (KeyError, TypeError, ValueError):
                continue
            if min_pixels > 0 and max_pixels >= min_pixels:
                pixel_bounds.append((min_pixels, max_pixels))
        if not pixel_bounds:
            pixel_bounds.append(self._vision_pixel_bounds())

        min_pixels = min(bounds[0] for bounds in pixel_bounds)
        max_pixels = max(bounds[1] for bounds in pixel_bounds)
        factor_area = factor * factor
        min_area = max(1, math.ceil(min_pixels / factor_area))
        max_area = max(min_area, max_pixels // factor_area)
        return min_area, max_area

    @staticmethod
    def _windows_along(dimension: int, window_side: int) -> int:
        """Windows the encoder produces along one merged-grid dimension.

        This mirrors `Qwen2_5_VisionModel.get_window_index_by_thw` rather than
        rounding up, because that padding is `window - dim % window`, which is
        a whole extra window when `dim` is an exact multiple instead of none.
        The extra window holds only padding, so its sequence length is zero --
        but it is still emitted in `window_seq_lens` and still counted as a
        context, so metadata sized with `ceil()` would come up short (a 4x4
        merged grid produces 4 windows, not 1).
        """
        return dimension // window_side + 1

    @staticmethod
    @lru_cache(maxsize=32)
    def _max_window_ratio(min_area: int, max_area: int,
                          window_side: int) -> Tuple[int, int]:
        """Return ``(windows, merged_tokens)`` with maximum ratio.

        A resized Qwen frame has positive integer merged-grid dimensions
        ``(h, w)`` and ``min_area <= h*w <= max_area``. Enumerating that
        bounded domain gives a tight ratio upper bound for both images and
        repeated video frames without assuming the runtime aspect ratio.
        """
        best_windows = 1
        best_area = min_area
        windows_along = Qwen2VLInputProcessorBase._windows_along
        for grid_h in range(1, max_area + 1):
            min_grid_w = max(1, math.ceil(min_area / grid_h))
            max_grid_w = max_area // grid_h
            for grid_w in range(min_grid_w, max_grid_w + 1):
                area = grid_h * grid_w
                windows = (windows_along(grid_h, window_side) *
                           windows_along(grid_w, window_side))
                if windows * best_area > best_windows * area:
                    best_windows = windows
                    best_area = area
        return best_windows, best_area

    def _validate_encoder_attention_geometry(
            self, grids_by_modality: Dict[str, torch.Tensor]) -> None:
        """Validate runtime grids against startup metadata-sizing bounds."""
        cfg = self.config.vision_config
        merge_size = cfg.spatial_merge_size
        min_area, max_area = self._post_merge_frame_area_bounds()
        window_side = max(1, cfg.window_size // merge_size // cfg.patch_size)
        max_windows, ratio_area = self._max_window_ratio(
            min_area, max_area, window_side)

        for modality, grids in grids_by_modality.items():
            for grid in grids:
                _, grid_h, grid_w = (int(value) for value in grid)
                if grid_h % merge_size or grid_w % merge_size:
                    raise ValueError(
                        f"Processed Qwen {modality} grid ({grid_h}, {grid_w}) "
                        f"must be divisible by spatial_merge_size={merge_size}")
                merged_h = grid_h // merge_size
                merged_w = grid_w // merge_size
                area = merged_h * merged_w
                windows = (self._windows_along(merged_h, window_side) *
                           self._windows_along(merged_w, window_side))
                if (area < min_area
                        or windows * ratio_area > max_windows * area):
                    raise ValueError(
                        f"Processed Qwen {modality} frame geometry "
                        f"({grid_h}, {grid_w}) exceeds the encoder attention "
                        "metadata capacity derived from the startup processor "
                        "geometry. Configure the processor geometry at startup "
                        "instead of lowering it per request.")

    def get_mm_encoder_attention_metadata_capacity(
            self, max_num_tokens: int) -> Optional[Dict[str, int]]:
        """Bound Qwen2.5 full/window segments using processor geometry.

        One atomic video item may contain enough temporal segments to consume
        the whole token budget, so the bound is token-based.
        """
        cfg = self.config.vision_config
        window_size = getattr(cfg, "window_size", None)
        if window_size is None:
            return None

        merge_unit = cfg.spatial_merge_size * cfg.spatial_merge_size
        min_area, max_area = self._post_merge_frame_area_bounds()
        min_frame_tokens = merge_unit * min_area
        full_capacity = max(1, max_num_tokens // min_frame_tokens)

        window_side = max(
            1, window_size // cfg.spatial_merge_size // cfg.patch_size)
        windows, area = self._max_window_ratio(min_area, max_area, window_side)
        window_capacity = max(1,
                              max_num_tokens * windows // (merge_unit * area))
        return {
            "full_attention": full_capacity,
            "window_attention": window_capacity,
        }

    def get_dummy_mm_data(
        self,
        *,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Build processed Qwen tensors for the profiler-selected items."""
        return self._dummy_mm_data_for_grids(max_num_encoder_tokens, mm_counts,
                                             dtype,
                                             self._get_dummy_grid_for_modality)

    def _dummy_mm_data_for_grids(
        self,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: Optional[torch.dtype],
        get_grid: Callable[[str, int], Optional[Tuple[int, int, int]]],
    ) -> Dict[str, Any]:
        """Build the processor payload and item metadata for a tower's legal grids."""
        if max_num_encoder_tokens <= 0:
            raise ValueError("max_num_encoder_tokens must be positive")

        mm_data: Dict[str, Any] = {}
        total_tokens = 0
        item_refs: list[tuple[str, int]] = []
        encoder_token_lengths: list[int] = []
        for modality, num_items in mm_counts.items():
            if modality not in ("image", "video"):
                raise ValueError(f"Unsupported vision modality: {modality}")
            if num_items < 0:
                raise ValueError(
                    f"Multimodal item counts must be nonnegative; got "
                    f"{num_items} for {modality}")
            if num_items == 0:
                continue

            grid = get_grid(modality, max_num_encoder_tokens)
            if grid is None:
                raise ValueError(
                    f"Qwen {modality} dummy does not fit within "
                    f"max_num_encoder_tokens={max_num_encoder_tokens}")
            item_tokens = math.prod(grid)
            total_tokens += num_items * item_tokens
            if total_tokens > max_num_encoder_tokens:
                raise ValueError(
                    "Requested multimodal dummy items exceed "
                    f"max_num_encoder_tokens={max_num_encoder_tokens}")
            mm_data.update(
                self._dummy_vision_data_for_grid(
                    modality=modality,
                    grid=grid,
                    num_items=num_items,
                    dtype=dtype,
                ))
            item_refs.extend((modality, i) for i in range(num_items))
            encoder_token_lengths.extend([item_tokens] * num_items)
        if item_refs:
            metadata = MultimodalItemMetadata(
                item_refs,
                encoder_token_lengths,
                [
                    tokens // self.spatial_merge_unit
                    for tokens in encoder_token_lengths
                ],
            )
            for modality in mm_data:
                metadata.input_partitions[
                    modality] = _qwen_vision_input_partitions(
                        mm_data, modality, metadata)
            mm_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata
        return mm_data

    def _dummy_mm_data_for_size(
        self,
        *,
        width: int,
        height: int,
        num_frames: int = 1,
        num_images: int = 1,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Build processed Qwen vision tensors of the requested geometry."""
        grid_t, grid_h, grid_w = self._grid_thw_for_size(
            width=width,
            height=height,
            num_frames=num_frames,
        )
        return self._dummy_vision_data_for_grid(
            modality="image",
            grid=(grid_t, grid_h, grid_w),
            num_items=max(num_images, 1),
            dtype=dtype,
        )

    def _dummy_vision_data_for_grid(
        self,
        *,
        modality: str,
        grid: Tuple[int, int, int],
        num_items: int,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Materialize processed Qwen tensors for one repeated grid."""
        if num_items <= 0:
            return {}
        if modality not in ("image", "video"):
            raise ValueError(f"Unsupported vision modality: {modality}")

        cfg = self.config.vision_config
        in_channels = getattr(cfg, "in_channels", None) or getattr(
            cfg, "in_chans", 3)
        temporal_patch_size = getattr(cfg, "temporal_patch_size", 1)
        in_dim = (in_channels * temporal_patch_size * cfg.patch_size *
                  cfg.patch_size)
        total_patches = num_items * math.prod(grid)
        pixel_values = torch.zeros(
            (total_patches, in_dim),
            dtype=dtype or self.dtype,
        )
        grid_thw = torch.tensor([grid] * num_items, dtype=torch.long)
        pixel_key = ("pixel_values"
                     if modality == "image" else "pixel_values_videos")
        grid_key = ("image_grid_thw"
                    if modality == "image" else "video_grid_thw")
        return {
            modality: {
                pixel_key: pixel_values,
                grid_key: grid_thw,
            }
        }

    @classmethod
    def _build_temporal_block(
        cls,
        config: PretrainedConfig,
        llm_grid_t: int,
        llm_grid_h: int,
        llm_grid_w: int,
        second_per_grid_t: float,
    ) -> np.ndarray:
        """Per-grid (3, llm_grid_t * llm_grid_h * llm_grid_w) position block.

        Qwen2VL / Qwen2_5_VL: when ``vision_config.tokens_per_second`` is set,
        scale the temporal axis by ``second_per_grid_t * tokens_per_second``
        (Qwen2_5 style); otherwise fall back to a plain ``np.indices`` grid.

        Subclasses with a different temporal scheme (e.g. Qwen3-VL uses
        separate timestamp tokens) override this hook.
        """
        tokens_per_second = getattr(config.vision_config, 'tokens_per_second',
                                    None)
        if tokens_per_second is not None:
            t_index = (np.arange(llm_grid_t).reshape(-1, 1) *
                       (second_per_grid_t * tokens_per_second))
            t_index = np.broadcast_to(
                t_index.astype(np.int64),
                (llm_grid_t, llm_grid_h * llm_grid_w),
            ).reshape(-1)
            h_idx = np.broadcast_to(
                np.arange(llm_grid_h).reshape(1, -1, 1),
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            w_idx = np.broadcast_to(
                np.arange(llm_grid_w).reshape(1, 1, -1),
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            return np.stack([t_index, h_idx, w_idx])
        return np.indices((llm_grid_t, llm_grid_h, llm_grid_w)).reshape(3, -1)

    @classmethod
    def get_rope_index(
        cls,
        config: PretrainedConfig,
        input_ids: Optional[torch.IntTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the 3D rope index based on image and video's temporal, height and width in LLM.

        Shared implementation for the Qwen2-VL family; the per-grid temporal
        block is built by ``cls._build_temporal_block``, which subclasses
        override when their temporal scheme differs (e.g. Qwen3-VL uses
        per-frame timestamp tokens instead of ``tokens_per_second``-scaled
        positions).

        Args:
            config: The HF's PretrainedConfig model configuration
            input_ids: Indices of input sequence tokens in the vocabulary
            image_grid_thw: The temporal, height and width of feature shape of each image in LLM
            video_grid_thw: The temporal, height and width of feature shape of each video in LLM
            attention_mask: Mask to avoid performing attention on padding token indices
            second_per_grid_ts: The time interval (in seconds) for each grid along the temporal dimension

        Returns:
            position_ids: A tensor of shape (3, batch_size, sequence_length)
            mrope_position_deltas: A tensor of shape (batch_size)
        """
        spatial_merge_size = config.vision_config.spatial_merge_size
        image_token_id = config.image_token_id
        video_token_id = config.video_token_id
        vision_start_token_id = config.vision_start_token_id

        # Handle case with no vision inputs
        if image_grid_thw is None and video_grid_thw is None:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(
                    input_ids.device)
                max_position_ids = position_ids.max(0, keepdim=False)[0].max(
                    -1, keepdim=True)[0]
                mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[
                    -1]
            else:
                position_ids = (torch.arange(input_ids.shape[1],
                                             device=input_ids.device).view(
                                                 1, 1, -1).expand(
                                                     3, input_ids.shape[0], -1))
                mrope_position_deltas = torch.zeros(
                    [input_ids.shape[0], 1],
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )
            return position_ids, mrope_position_deltas

        # numpy-based vectorized impl: ~2-3× faster than the torch loop
        # version on CPU since per-image/video work is small tensor
        # allocations dominated by Python+dispatch overhead. Output tensors
        # are placed back on `input_ids.device`.
        input_device = input_ids.device
        input_dtype = input_ids.dtype
        ids_np = input_ids.detach().cpu().numpy()
        attn_np = (np.ones_like(ids_np) if attention_mask is None else
                   attention_mask.detach().cpu().numpy())
        image_grid_np = (image_grid_thw.detach().cpu().numpy()
                         if image_grid_thw is not None else None)
        video_grid_np = (video_grid_thw.detach().cpu().numpy()
                         if video_grid_thw is not None else None)
        if second_per_grid_ts is not None and isinstance(
                second_per_grid_ts, torch.Tensor):
            second_per_grid_ts_np = second_per_grid_ts.detach().cpu().numpy()
        else:
            second_per_grid_ts_np = second_per_grid_ts
        B, S = ids_np.shape
        position_ids_np = np.ones((3, B, S), dtype=ids_np.dtype)
        deltas = []
        image_index = 0
        video_index = 0
        for i in range(B):
            mask_i = attn_np[i] == 1
            seq = ids_np[i][mask_i]
            vision_start_indices = np.flatnonzero(seq == vision_start_token_id)
            vision_tokens = (seq[vision_start_indices +
                                 1] if vision_start_indices.size else seq[:0])
            image_nums = int((vision_tokens == image_token_id).sum())
            video_nums = int((vision_tokens == video_token_id).sum())
            seq_list = seq.tolist()
            llm_pos_ids_list = []
            st = 0
            remain_images, remain_videos = image_nums, video_nums
            # A video can have many frame spans before the next image. Reuse
            # either modality's next position until the cursor passes it.
            ed_image = ed_video = -1
            for _ in range(image_nums + video_nums):
                if remain_images == 0:
                    ed_image = len(seq_list) + 1
                elif ed_image < st:
                    ed_image = seq_list.index(image_token_id, st)
                if remain_videos == 0:
                    ed_video = len(seq_list) + 1
                elif ed_video < st:
                    ed_video = seq_list.index(video_token_id, st)
                if ed_image < ed_video:
                    t = int(image_grid_np[image_index][0])
                    h = int(image_grid_np[image_index][1])
                    w = int(image_grid_np[image_index][2])
                    second_per_grid_t = 0
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t = int(video_grid_np[video_index][0])
                    h = int(video_grid_np[video_index][1])
                    w = int(video_grid_np[video_index][2])
                    if second_per_grid_ts_np is not None:
                        second_per_grid_t = float(
                            second_per_grid_ts_np[video_index])
                    else:
                        second_per_grid_t = 1.0
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_grid_t = t
                llm_grid_h = h // spatial_merge_size
                llm_grid_w = w // spatial_merge_size
                text_len = ed - st
                st_idx = llm_pos_ids_list[-1].max(
                ) + 1 if llm_pos_ids_list else 0
                if text_len > 0:
                    llm_pos_ids_list.append(
                        np.broadcast_to(np.arange(text_len), (3, text_len)) +
                        st_idx)
                block = cls._build_temporal_block(config, llm_grid_t,
                                                  llm_grid_h, llm_grid_w,
                                                  second_per_grid_t)
                llm_pos_ids_list.append(block + text_len + st_idx)
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w
            if st < len(seq_list):
                st_idx = llm_pos_ids_list[-1].max(
                ) + 1 if llm_pos_ids_list else 0
                text_len = len(seq_list) - st
                llm_pos_ids_list.append(
                    np.broadcast_to(np.arange(text_len), (3, text_len)) +
                    st_idx)
            llm_positions = np.concatenate(llm_pos_ids_list,
                                           axis=1).reshape(3, -1)
            position_ids_np[:, i, mask_i] = llm_positions
            deltas.append(
                int(llm_positions.max()) + 1 - int(ids_np[i].shape[0]))
        position_ids = torch.from_numpy(position_ids_np).to(device=input_device,
                                                            dtype=input_dtype)
        mrope_position_deltas = torch.tensor(deltas,
                                             device=input_device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    def _prepare_video_inputs(
            self, images: list | None, video_data: Any,
            mm_processor_kwargs: dict) -> tuple[Any, list | None, dict]:
        if video_data is not None and not isinstance(video_data, (list, tuple)):
            video_data = [video_data]
        videos = [getattr(item, "frames", item)
                  for item in video_data] if video_data else None
        frames = videos
        kwargs = dict(mm_processor_kwargs)
        processor = self.processor
        if videos and getattr(processor, "video_processor", None) is not None:
            frames, kwargs = prepare_video_inputs(video_data, kwargs,
                                                  processor.video_processor,
                                                  self.video_frame_sampler)
            patch = processor.video_processor.temporal_patch_size
            if kwargs.get("videos_kwargs",
                          {}).get("temporal_patch_size",
                                  kwargs.get("temporal_patch_size",
                                             patch)) != patch:
                raise ValueError(
                    f"Video temporal_patch_size must match the checkpoint value ({patch})"
                )
        processor = _qwen_processor_for_media(processor, kwargs, images, videos)
        return processor, frames, kwargs

    def _preprocess(self, text: str, mm_data: Dict[str, Any],
                    mm_processor_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        images = mm_data.get("image")
        processor, videos, proc_kwargs = self._prepare_video_inputs(
            images, mm_data.get("video"), mm_processor_kwargs)
        # transformers 5.x's ``ProcessorMixin._merge_kwargs`` strictly
        # validates per-modality kwargs against the processor's TypedDict.
        # Processor *output* keys (``video_grid_thw``, ``pixel_values``, ...)
        # round-trip into the validator via tokenizer ``init_kwargs`` /
        # ``model_input_names`` and would trip ``TypeError:
        # merged_typed_dict.__init__() got an unexpected keyword argument
        # 'video_grid_thw'``. ``_install_processor_output_validation_filter``
        # (called from ``__init__``) installs a process-wide filter that drops
        # those keys before the validator sees them.
        processed = processor(text=[text],
                              images=images,
                              videos=videos,
                              padding=True,
                              return_tensors='pt',
                              **proc_kwargs)
        if videos and "second_per_grid_ts" in processed:
            records = proc_kwargs.get("videos_kwargs",
                                      proc_kwargs)["video_metadata"]
            patch_size = processor.video_processor.temporal_patch_size
            # HF's values, from the records it was given (frames are not
            # sampled again), before it rounds them to the default dtype.
            seconds = [
                patch_size / VideoMetadata(**record).sampled_fps
                for record in records
            ]
            # HF averages over the full source duration. For an incomplete
            # span, use the observed interval between delivered source frames.
            for i, record in enumerate(records):
                indices = record["frames_indices"]
                # A repeated frame counts as delivered but adds no source time.
                distinct = list(dict.fromkeys(indices))
                if len(distinct) == 1:
                    # Every temporal group shows the same source instant.
                    seconds[i] = 0.0
                elif all(b >= a for a, b in zip(indices, indices[1:])):
                    span = distinct[-1] - distinct[0]
                    step = span / (len(distinct) - 1)
                    total = record["total_num_frames"]
                    if record.get("fps") and span + 2 * step <= total:
                        # HF's frames / duration, over the span the frames cover.
                        seconds[i] = (patch_size * (span + step) /
                                      (len(indices) * record["fps"]))
            for i, value in enumerate(seconds):
                processed["second_per_grid_ts"][i] = value
            processed[_SECONDS_PER_GRID] = seconds
        return processed

    def _postprocess(self, input_ids: torch.IntTensor) -> torch.IntTensor:
        # Keep image / vision / video placeholders in-vocab; the model engine
        # locates mm positions via ``torch.isin(input_ids, mm_token_ids)`` and
        # the previous ``vocab_size + 1`` OOV remap is no longer needed.
        return input_ids

    def get_mm_token_ids(self) -> Optional[torch.Tensor]:
        """Surface the in-vocab image / vision / video placeholder IDs so that
        ``maybe_compute_mm_embed_cumsum`` builds ``embed_mask_cumsum`` via
        ``torch.isin(input_ids, mm_token_ids)`` instead of the OOV
        ``>= vocab_size`` fallback (which would miss all positions now that the
        ``_postprocess`` OOV remap is gone).
        """
        ids = [
            tid for tid in (
                getattr(self.config, 'image_token_id', None),
                getattr(self.config, 'vision_token_id', None),
                getattr(self.config, 'video_token_id', None),
            ) if tid is not None
        ]
        return torch.tensor(ids, dtype=torch.int32) if ids else None

    def get_mrope_config(
            self,
            input_ids: torch.IntTensor,
            image_grid_thw: torch.LongTensor,
            video_grid_thw: torch.LongTensor,
            attention_mask: torch.Tensor,
            second_per_grid_ts: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        # Dispatch via ``type(self)`` so subclasses (e.g. Qwen3-VL) get their
        # overridden ``get_rope_index`` instead of the base implementation.
        mrope_position_ids, mrope_position_deltas = type(self).get_rope_index(
            self.config, input_ids, image_grid_thw, video_grid_thw,
            attention_mask, second_per_grid_ts)
        _check_mrope_positions_fit_int32(mrope_position_ids)

        mrope_config = {}
        mrope_config['mrope_position_ids'] = mrope_position_ids.to(
            'cpu').clone()
        mrope_config['mrope_position_deltas'] = mrope_position_deltas.to(
            'cpu').to(torch.int32).clone()
        return mrope_config

    # Qwen-VL prompt placeholders for one image or video item. A video is
    # framed by vision start / end; Qwen3-VL also accepts it bare.
    _EXTERNAL_PLACEHOLDER_RE = re.compile(
        r"(?P<framed_video><\|vision_start\|><\|video_pad\|><\|vision_end\|>)"
        r"|(?P<video><\|video_pad\|>)|(?P<image><\|image_pad\|>)")
    _IMAGE_PAD = "<|image_pad|>"
    _VIDEO_PAD = "<|video_pad|>"
    _VISION_START = "<|vision_start|>"
    _VISION_END = "<|vision_end|>"

    # Video metadata keys besides video_grid_thw. Qwen2-VL / Qwen2.5-VL scale
    # the mRoPE time axis by the seconds per temporal patch.
    _VIDEO_TIMING_KEYS: ClassVar[FrozenSet[str]] = frozenset(
        {"second_per_grid_ts"})

    def _external_embedding_width(self) -> int:
        """Row width of an attached embedding: the text hidden size."""
        return self.config.text_config.hidden_size

    def _resolve_external_video_timing(
            self, name: str, grid: Tuple[int, int, int],
            metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Validate video timing and return what prompt and mRoPE need.

        HF derives ``second_per_grid_ts`` as ``temporal_patch_size / fps``
        from the sampled frame rate. Rows and grid do not determine it, so it
        is required. Zero is valid: the raw path gives it to a clip whose
        temporal groups all show one source instant.
        """
        if "second_per_grid_ts" not in metadata:
            raise ValueError(f"{name} requires 'second_per_grid_ts' "
                             "(temporal_patch_size / sampled fps)")
        second_per_grid_t = _as_positive_float(metadata["second_per_grid_ts"],
                                               "second_per_grid_ts",
                                               allow_zero=True)
        # The timing tensor takes the default dtype, which may be float32, so
        # the time scale is held to float32's range under any default.
        if second_per_grid_t > torch.finfo(torch.float32).max:
            raise ValueError(
                f"{name}: time scale {second_per_grid_t} seconds per grid "
                "overflows float32")
        return {"second_per_grid_t": second_per_grid_t}

    def _expand_external_video_placeholder(
            self, item: _AttachedItem, framed: bool) -> Tuple[str, List[int]]:
        """Prompt text for one video with one pad per run, and the run lengths.

        mRoPE gives video positions only to pads that follow vision start, so
        a bare placeholder is rejected rather than given text positions.
        """
        if not framed:
            raise ValueError(
                f"{type(self).__name__} needs video placeholders framed as "
                "<|vision_start|><|video_pad|><|vision_end|>")
        return (self._VISION_START + self._VIDEO_PAD + self._VISION_END,
                [item.num_rows])

    def _validate_attached_item(self, modality: str, index: int, embedding: Any,
                                metadata: Dict[str, Any]) -> _AttachedItem:
        """Check one item's keys, tensor and grid, then resolve its timing."""
        name = f"{modality} embedding {index}"
        grid_key = f"{modality}_grid_thw"
        allowed = {grid_key}
        if modality == "video":
            allowed |= self._VIDEO_TIMING_KEYS
        unknown = set(metadata) - allowed
        if unknown:
            raise ValueError(f"{name} has unknown keys {sorted(unknown)}; "
                             f"{type(self).__name__} takes {sorted(allowed)}")
        # The cache key hashes the metadata as passed, and None has no hash.
        absent = sorted(key for key, value in metadata.items() if value is None)
        if absent:
            raise ValueError(f"{name}: omit {absent} instead of passing None")
        embedding = _check_attached_embedding(embedding, name)
        width = self._external_embedding_width()
        if embedding.shape[1] != width:
            raise ValueError(f"{name} has width {embedding.shape[1]}, "
                             f"expected {width}")
        if grid_key not in metadata:
            # mRoPE positions depend on the grid, which the rows alone do not
            # give; take it from the model's image or video processor.
            raise ValueError(
                f"{name} requires '{grid_key}' for mRoPE positions; pass the "
                f"item as {{'mm_embeddings': rows, '{grid_key}': (t, h, w), "
                "...}")
        grid = _as_int_tuple(metadata[grid_key], grid_key, max_len=3)
        if len(grid) != 3:
            raise ValueError(f"{name}: {grid_key} must have 3 entries "
                             f"(t, h, w), got {grid}")
        if any(dim <= 0 for dim in grid):
            raise ValueError(
                f"{name}: {grid_key} entries must be positive, got {grid}")
        t, h, w = grid
        if modality == "image" and t != 1:
            raise ValueError(
                f"{name}: image_grid_thw must have t == 1, got {t}")
        merge = self.config.vision_config.spatial_merge_size
        if h % merge or w % merge:
            raise ValueError(
                f"{name}: grid height and width must be multiples of the "
                f"spatial merge size {merge}, got {grid}")
        expected_rows = t * (h // merge) * (w // merge)
        if expected_rows != embedding.shape[0]:
            raise ValueError(f"{name} has {embedding.shape[0]} rows but its "
                             f"grid {grid} gives {expected_rows}")
        timing = (self._resolve_external_video_timing(name, grid, metadata)
                  if modality == "video" else {})
        return _AttachedItem(modality, index, embedding, grid, timing)

    def _attach_multimodal_embeddings_impl(
        self,
        inputs: TextPrompt,
        multimodal_embedding: Dict[str, Any],
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Build a request from precomputed image / video embeddings.

        Each modality holds a tensor, an item dict ``{"mm_embeddings": rows,
        "<modality>_grid_thw": (t, h, w), ...timing}``, or a list of them, in
        the order of that modality's prompt placeholders. The prompt is
        expanded exactly as the HF processor expands it for the equivalent raw
        media (including Qwen3 frame timestamps). The request carries mRoPE
        positions; the wrapper keys each item by its rows and the metadata
        passed with them.
        """
        # Processors that build disaggregated prefill prompts from embedding
        # handles also expand attached embeddings.
        if not getattr(self, "support_mm_disagg", False):
            raise NotImplementedError(
                f"{type(self).__name__} does not support external multimodal embeddings"
            )
        if not isinstance(multimodal_embedding, dict):
            raise ValueError("multimodal_embedding must be a dictionary")
        unsupported = set(multimodal_embedding) - {"image", "video"}
        if unsupported:
            raise ValueError(
                f"Unsupported modalities {sorted(unsupported)} for external "
                "multimodal embeddings; supported: ['image', 'video']")
        given: Dict[str, Tuple[List[Any], List[Dict[str, Any]]]] = {}
        for modality, entries in multimodal_embedding.items():
            if not isinstance(entries, (torch.Tensor, dict, list, tuple)):
                raise TypeError(
                    f"multi_modal_embeddings['{modality}'] must be a tensor, "
                    "dict, or a list of them")
            given[modality] = split_multimodal_embedding_items(entries)
        if not any(tensors for tensors, _ in given.values()):
            raise ValueError("At least one multimodal embedding is required")
        text_prompt = inputs.get("prompt")
        if not text_prompt:
            raise ValueError("Text prompt is required but not provided")

        # Pair each placeholder with the next item of its modality, in prompt
        # order. HF replaces framed video placeholders before bare ones, so a
        # mix of both forms would reorder videos.
        matches = list(self._EXTERNAL_PLACEHOLDER_RE.finditer(text_prompt))
        if {"video", "framed_video"} <= {m.lastgroup for m in matches}:
            raise ValueError(
                "Prompt mixes bare <|video_pad|> and framed "
                "<|vision_start|><|video_pad|><|vision_end|> placeholders; "
                "use one form for all videos")
        items: List[_AttachedItem] = []
        consumed = {"image": 0, "video": 0}
        pieces: List[str] = []
        # Rows each pad of the compact prompt expands to, in prompt order.
        pad_runs: List[int] = []
        last_end = 0
        for match in matches:
            modality = "image" if match.lastgroup == "image" else "video"
            tensors, metadata = given.get(modality, ([], []))
            index = consumed[modality]
            if index >= len(tensors):
                raise ValueError(
                    f"Prompt has more {modality} placeholders than {modality} "
                    f"embeddings ({len(tensors)})")
            consumed[modality] += 1
            item = self._validate_attached_item(modality, index, tensors[index],
                                                metadata[index])
            items.append(item)
            pieces.append(text_prompt[last_end:match.start()])
            if modality == "image":
                # mRoPE gives image positions only to pads that follow vision
                # start, so an unframed image would get text positions.
                if not (text_prompt.endswith(self._VISION_START, 0,
                                             match.start()) and
                        text_prompt.startswith(self._VISION_END, match.end())):
                    raise ValueError(
                        f"{type(self).__name__} needs image placeholders "
                        "framed as <|vision_start|><|image_pad|><|vision_end|>")
                pieces.append(self._IMAGE_PAD)
                pad_runs.append(item.num_rows)
            else:
                text, runs = self._expand_external_video_placeholder(
                    item, match.lastgroup == "framed_video")
                pieces.append(text)
                pad_runs.extend(runs)
            last_end = match.end()
        pieces.append(text_prompt[last_end:])
        for modality, (tensors, _) in given.items():
            if consumed[modality] != len(tensors):
                raise ValueError(
                    f"Prompt has {consumed[modality]} {modality} placeholders "
                    f"but {len(tensors)} {modality} embeddings were given")
        # The pads are added special tokens, so tokenizing one pad per run and
        # repeating its id gives the ids of the fully expanded text.
        compact_ids = self.tokenizer("".join(pieces),
                                     return_tensors="pt").input_ids[0].tolist()
        pad_ids = {
            self.tokenizer.convert_tokens_to_ids(pad)
            for pad in (self._IMAGE_PAD, self._VIDEO_PAD)
        }
        prompt_token_ids: List[int] = []
        runs = iter(pad_runs)
        for token_id in compact_ids:
            if token_id in pad_ids:
                run = next(runs, None)
                if run is None:
                    raise ValueError(
                        "Prompt text holds more image / video pads than the "
                        "attached embeddings")
                prompt_token_ids.extend([token_id] * run)
            else:
                prompt_token_ids.append(token_id)
        if next(runs, None) is not None:
            raise ValueError("Prompt tokenized to fewer image / video pads "
                             "than the attached embeddings")
        # mRoPE reads the token after every vision start.
        if prompt_token_ids[-1:] == [self.config.vision_start_token_id]:
            raise ValueError(
                "Prompt ends with <|vision_start|>; each vision start needs a "
                "following image or video placeholder")

        def grids(modality: str) -> Optional[torch.Tensor]:
            """Grids of one modality's items, in prompt order."""
            rows = [
                item.grid_thw for item in items if item.modality == modality
            ]
            return torch.tensor(rows, dtype=torch.long) if rows else None

        time_scales = [
            item.timing["second_per_grid_t"] for item in items
            if "second_per_grid_t" in item.timing
        ]
        # Built as HF builds the raw request's, in the default dtype, so both
        # truncate the temporal positions alike.
        second_per_grid_ts = (torch.tensor(time_scales)
                              if time_scales else None)
        mrope_input_ids = torch.tensor(prompt_token_ids,
                                       dtype=torch.long).unsqueeze(0)
        multimodal_data = {
            "multimodal_embedding": [item.embedding for item in items],
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY:
            MultimodalItemMetadata(
                [(item.modality, item.index) for item in items],
                output_embedding_lengths=[item.num_rows for item in items]),
            "mrope_config":
            self.get_mrope_config(mrope_input_ids, grids("image"),
                                  grids("video"),
                                  torch.ones_like(mrope_input_ids),
                                  second_per_grid_ts),
        }
        return prompt_token_ids, {"multimodal_data": multimodal_data}

    @nvtx_range("Qwen2VLInputProcessorBase forward()")
    @torch.inference_mode()
    def call_with_text_prompt(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        text_prompt, mm_data, mm_processor_kwargs = inputs.get("prompt"), \
                        inputs.get("multi_modal_data", {}), inputs.get("mm_processor_kwargs", {})

        # Text-only fast path: skip the multi-modal HF processor (tokenizer
        # output matches it bit-exactly when `images` / `videos` are `None`)
        # and emit no multimodal data at all. Without vision spans the M-RoPE
        # coordinates degenerate to the scalar token positions on all three
        # axes and the position delta is zero, which is exactly what the model
        # engine falls back to for a request carrying no `mrope_config`.
        # Synthesizing them would cost an O(seq_len) (3, 1, N) tensor per
        # request that the engine then moves to device, and in disaggregated
        # serving the prefill worker re-registers that tensor as a CUDA IPC
        # handle no one ever consumes.
        if not mm_data:
            # The cache exists only for a tokenizer that adds no special
            # tokens (__init__), so add_special_tokens cannot change the ids.
            ids = self._encode_with_tokenization_cache(
                text_prompt, sampling_params, adds_no_special_tokens=True)
            if ids is not None:
                return ids, None
            input_ids = self.tokenizer(text_prompt,
                                       return_tensors="pt").input_ids
            return input_ids[0].to(torch.int32).tolist(), None

        processed_inputs = self._preprocess(text_prompt, mm_data,
                                            mm_processor_kwargs)
        return self._package_processed_inputs(processed_inputs)

    def _package_processed_inputs(
        self,
        processed_inputs: Dict[str, Any],
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        multimodal_data = {}
        pixel_values = processed_inputs.get('pixel_values', None)
        if pixel_values is not None:
            multimodal_data["image"] = {
                "pixel_values":
                pixel_values.to(torch.uint8 if "image" in processed_inputs.get(
                    "vision_normalization", {}) else self.dtype),
                "image_grid_thw":
                processed_inputs.get('image_grid_thw')
            }

        pixel_values_videos = processed_inputs.get('pixel_values_videos', None)
        if pixel_values_videos is not None:
            multimodal_data["video"] = {
                "pixel_values_videos":
                pixel_values_videos.to(
                    torch.uint8 if "video" in processed_inputs.
                    get("vision_normalization", {}) else self.dtype),
                "video_grid_thw":
                processed_inputs.get('video_grid_thw')
            }
            if self.exports_attachable_metadata:
                multimodal_data[self._VIDEO_TIMING_STASH] = (
                    self._video_embedding_timing(processed_inputs))

        for modality, normalization in processed_inputs.get(
                "vision_normalization", {}).items():
            multimodal_data[modality]["vision_normalization"] = normalization

        # Computed from the fused ids so the vision spans get their per-axis
        # coordinates.
        mrope_config = self.get_mrope_config(
            processed_inputs['input_ids'],
            processed_inputs.get('image_grid_thw', None),
            processed_inputs.get('video_grid_thw', None),
            processed_inputs.get('attention_mask', None),
            processed_inputs.get('second_per_grid_ts', None))
        multimodal_data["mrope_config"] = mrope_config

        fused_input_ids = self._postprocess(processed_inputs['input_ids'][0])

        return fused_input_ids.to(torch.int32).tolist(), {
            "multimodal_data": multimodal_data,
        }


def _qwen_vision_groups(
    encode: Callable,
    build_batched_input: Callable = _qwen_vision_batch,
) -> Tuple[EncoderGroup, ...]:
    return (EncoderGroup(("image", "video"), encode, build_batched_input), )


class Qwen2VisionModelBase(nn.Module):

    def __init__(self, model_config: ModelConfig[PretrainedConfig],
                 model_class: Union[type[PreTrainedModel],
                                    type[torch.nn.Module]]):
        super().__init__()
        self.model_config = model_config
        self.model_dtype = self.model_config.pretrained_config.torch_dtype
        self.config = self.model_config.pretrained_config.vision_config
        self.config.num_attention_heads = self.config.num_heads

        # NOTE: Re-setting QuantConfig to exclude vision encoder weights from quantization load.
        self.model_config.quant_config = QuantConfig(
            kv_cache_quant_algo=self.model_config.quant_config.
            kv_cache_quant_algo)

        if model_class in [
                Qwen2VisionTransformerPretrainedModel,
                Qwen2_5_VisionTransformerPretrainedModel
        ]:
            # NOTE: For Qwen2VL, we use flash_attention_2 for attention implementation to avoid OOM issue.
            self.config._attn_implementation = 'flash_attention_2'
            self.visual = MultimodalModelMixin._cast_multimodal_encoder_dtype(
                model_class(model_config.pretrained_config.vision_config),
                self.model_dtype).eval()
        elif model_class == Qwen2_5_VisionModel:
            vision_config = self.model_config.with_encoder_attention_backend(
                "vision")
            if vision_config is not self.model_config:
                # The encoder keeps no KV cache, and FlashInfer rejects FP8
                # KV-cache quantization without one.
                vision_config.quant_config = QuantConfig()
            self.model_config = vision_config
            self.visual = MultimodalModelMixin._cast_multimodal_encoder_dtype(
                model_class(self.model_config), self.model_dtype)
        else:
            raise NotImplementedError(
                f"Model class {model_class} not implemented")

    def _split_fused_vision_qkv_tensor(
        self, tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split HF fused `attn.qkv` along output dim (dim 0 for Linear).

        Qwen2.5-VL vision is **MHA** (`num_key_value_heads == num_heads`): Q, K, and V
        each occupy `num_heads * head_dim` — three equal blocks.

        EXAONE-4.5 vision is **GQA**: Q uses `num_heads * head_dim`, K and V each use
        `num_key_value_heads * head_dim` (asymmetric split).
        """
        cfg = self.config
        num_heads = cfg.num_heads
        num_kv_heads = getattr(cfg, "num_key_value_heads", None)
        if num_kv_heads is None:
            num_kv_heads = num_heads
        head_dim, rem = divmod(cfg.hidden_size, num_heads)
        if rem != 0:
            raise ValueError(
                f"vision hidden_size {cfg.hidden_size} not divisible by "
                f"num_heads {num_heads}")
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        # Fused Linear out_features = Q + K + V along dim 0 of the weight (or bias).
        fused_out_features = q_dim + 2 * kv_dim
        leading_dim = tensor.shape[0]
        if leading_dim == fused_out_features:
            # GQA (e.g. EXAONE-4.5 vision) or MHA with fused length matching config.
            return (tensor[:q_dim], tensor[q_dim:q_dim + kv_dim],
                    tensor[q_dim + kv_dim:])
        if num_kv_heads == num_heads and leading_dim % 3 == 0:
            # MHA (e.g. Qwen2.5-VL vision): three equal Q/K/V blocks; used if fused
            # leading dim is a triple split but does not match `fused_out_features`.
            dim_shape = leading_dim // 3
            return (tensor[:dim_shape], tensor[dim_shape:2 * dim_shape],
                    tensor[2 * dim_shape:])
        raise ValueError(
            f"Fused vision qkv leading dim is {leading_dim}, "
            f"want {fused_out_features} from config (q_dim={q_dim}, kv_dim={kv_dim}) "
            f"or for MHA a length divisible by 3; "
            f"num_heads={num_heads}, num_key_value_heads={num_kv_heads}, "
            f"head_dim={head_dim}.")

    def load_weights(self, weights: Dict):
        visual_weights = filter_weights("visual", weights)
        converted_weights = dict()
        if isinstance(self.visual, (Qwen2VisionTransformerPretrainedModel,
                                    Qwen2_5_VisionTransformerPretrainedModel)):
            self.visual.load_state_dict(visual_weights, strict=True)
            return

        qkv_pattern = re.compile(r'(.*?)attn\.qkv\.(.*)')
        for name in visual_weights:
            # Handle with weights and bias for vision transformer's qkv projection.
            match = qkv_pattern.match(name)
            if match:
                prefix, suffix = match.groups()
                q_name = f"{prefix}attn.q_proj.{suffix}"
                k_name = f"{prefix}attn.k_proj.{suffix}"
                v_name = f"{prefix}attn.v_proj.{suffix}"
                q_part, k_part, v_part = self._split_fused_vision_qkv_tensor(
                    visual_weights[name])
                converted_weights[q_name] = q_part
                converted_weights[k_name] = k_part
                converted_weights[v_name] = v_part
            else:
                converted_weights[name] = visual_weights[name]
        pattern_mapping = {
            r'(.*?)attn.proj.(.*)': r'\1attn.o_proj.\2',
            r'(.*?)mlp.fc1.(.*)': r'\1mlp.up_proj.\2',
            r'(.*?)mlp.fc2.(.*)': r'\1mlp.down_proj.\2',
        }
        _load_weights_impl(self.visual,
                           converted_weights,
                           params_map=pattern_mapping)

    def _encode_batched(self, pixel_values: torch.Tensor,
                        grid_thw: torch.Tensor) -> torch.Tensor:
        embed = self.visual(pixel_values, grid_thw=grid_thw)
        if isinstance(embed, BaseModelOutputWithPooling):
            embed = embed.pooler_output
        return embed

    @property
    def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:
        return _qwen_vision_groups(self._encode_batched)

    @nvtx_range("Qwen2VisionModelBase forward()")
    @torch.inference_mode()
    def forward(
            self,
            multimodal_params: List[MultimodalParams]) -> List[torch.Tensor]:
        return [
            encode_multimodal_by_groups(self.mm_encoder_groups,
                                        multimodal_params, self)
        ]


class Qwen2_5_VLVisionAttention(Attention):

    def __init__(self,
                 model_config: ModelConfig[PretrainedConfig],
                 layer_idx: int,
                 reduce_output: bool = True) -> None:

        config = model_config.pretrained_config.vision_config
        # Composite VLM configs (transformers 5.x strict mode) keep
        # `max_position_embeddings` inside `text_config` rather than at
        # the top level; fall back to it when the parent doesn't expose it.
        max_position_embeddings = getattr(model_config.pretrained_config,
                                          "max_position_embeddings", None)
        if max_position_embeddings is None:
            text_config = getattr(model_config.pretrained_config, "text_config",
                                  None)
            max_position_embeddings = getattr(text_config,
                                              "max_position_embeddings", None)
        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_heads,
            num_key_value_heads=getattr(config, "num_key_value_heads", None)
            or config.num_heads,
            max_position_embeddings=max_position_embeddings,
            bias=True,
            pos_embd_params=None,
            rope_fusion=False,
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
            reduce_output=reduce_output,
            # The vision encoder's head_dim is derived from its own
            # hidden_size; don't inherit head_dim mirrored from the text
            # sub-config onto the top-level pretrained_config.
            head_dim=config.hidden_size // config.num_heads,
            # Vision attention runs from the outer VL wrapper (outside the
            # compiled LM region). A registered layer would take
            # `attn_custom_op_inplace` under torch.compile or a breakable
            # CUDA graph, which looks `attention_metadata` up in the global
            # `extra_attrs` -- the LM decoder's metadata, set by
            # `DecoderRunner._model_forward` -- so vision FMHA would get the
            # LM's S/num_contexts with vision's head_dim and dispatch fails
            # (`FMHA kernels are not found ... D: <vision_head_dim>`).
            # Unregistered, `forward_impl` takes the eager path that uses
            # vision's own `attn_metadata`.
            register_to_config=False,
        )

    def apply_rope(self,
                   q: torch.Tensor,
                   k: Optional[torch.Tensor],
                   v: Optional[torch.Tensor],
                   position_ids: Optional[torch.IntTensor] = None,
                   position_embeddings: Optional[Tuple[torch.Tensor,
                                                       torch.Tensor]] = None,
                   packed_qk: Optional[torch.Tensor] = None):
        seq_len, _ = q.size()
        cos, sin = position_embeddings

        # FlashInfer fused RoPE assumes head_size is a multiple of 64 (see
        # custom op RoPE docs / FlashInfer tests). Qwen2.5-VL vision
        # uses head_dim=80 (e.g. 1280 hidden / 16 heads), so use PyTorch RoPE.
        if IS_FLASHINFER_AVAILABLE and self.head_dim % 64 == 0 and position_ids is not None:
            try:
                # flashinfer requires cos_sin_cache in float32; upstream may cache
                # cos/sin in the vision tower dtype (e.g. bf16) as a perf hint.
                cos_sin_cache = torch.cat([cos, sin], dim=-1).to(
                    torch.float32).contiguous()
                flashinfer_apply_rope_with_cos_sin_cache_inplace(
                    position_ids,
                    q,
                    k,
                    self.head_dim,
                    cos_sin_cache,
                    is_neox=True,
                )
                return q, k, v
            except (RuntimeError, ValueError) as err:
                logger.warning(
                    "Qwen2.5-VL vision RoPE: FlashInfer failed (%s); "
                    "falling back to PyTorch RotaryEmbedding.apply_rotary_pos_emb.",
                    err,
                )

        # cos/sin are typically already in `q.dtype` upstream; `.to`
        # short-circuits when the dtype already matches, so this is a
        # safety net for callers / quantization paths that didn't pre-cast.
        cos = cos.to(dtype=q.dtype)
        sin = sin.to(dtype=q.dtype)
        q = q.view(seq_len, -1, self.head_dim)
        k = k.view(seq_len, -1, self.head_dim)
        v = v.view(seq_len, -1, self.head_dim)
        if _flash_attn_apply_rotary is None:
            # Rotate in place, like the FlashInfer and flash_attn paths, so
            # `forward` can pass the fused QKV projection buffer directly.
            q.copy_(
                RotaryEmbedding.apply_rotary_pos_emb(
                    q.unsqueeze(0), cos, sin, unsqueeze_dim=1).squeeze(0))
            k.copy_(
                RotaryEmbedding.apply_rotary_pos_emb(
                    k.unsqueeze(0), cos, sin, unsqueeze_dim=1).squeeze(0))
        elif packed_qk is not None:
            # The caller supplies the Q/K prefix of the fused projection, so
            # its provenance is explicit and the excluded V suffix is untouched.
            qk = packed_qk.view(1, seq_len, 2 * q.shape[1], self.head_dim)
            _flash_attn_apply_rotary(qk,
                                     cos,
                                     sin,
                                     interleaved=False,
                                     inplace=True)
        else:
            # flash_attn Triton kernel: single launch per tensor. cos/sin
            # are expected as `[seqlen, head_dim/2]`. The PyTorch path
            # built `RotaryEmbedding.apply_rotary_pos_emb` with cos/sin
            # already in that layout (see `get_rotary_pos_emb_window_data`).
            # The kernel takes 4D `(batch, seq, nheads, headdim)`; add a
            # batch dim, run in-place, then drop it.
            q4 = q.unsqueeze(0)
            k4 = k.unsqueeze(0)
            _flash_attn_apply_rotary(q4,
                                     cos,
                                     sin,
                                     interleaved=False,
                                     inplace=True)
            _flash_attn_apply_rotary(k4,
                                     cos,
                                     sin,
                                     interleaved=False,
                                     inplace=True)
        q, k, v = q.reshape(seq_len, -1), k.reshape(seq_len,
                                                    -1), v.reshape(seq_len, -1)
        return q, k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        position_ids: Optional[torch.IntTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        # NOTE: Qwen2.5-VL vision attention needs a custom forward: the generic
        # Attention path does not accept precomputed (cos, sin) position_embeddings,
        # and vision RoPE may use FlashInfer with explicit position_ids.

        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv, None, None
        q, k, v = self.split_qkv(q, k, v)

        packed_qk = (qkv[..., :self.q_size +
                         self.kv_size] if q.shape == k.shape else None)
        q, k, v = self.apply_rope(q,
                                  k,
                                  v,
                                  position_ids,
                                  position_embeddings,
                                  packed_qk=packed_qk)
        reuse_qkv = False
        if self.support_fused_qkv:
            # Only reuse the projection when RoPE preserves every original
            # view's storage, offset, shape, stride, and dtype.
            projected_qkv = qkv.split([self.q_size, self.kv_size, self.kv_size],
                                      dim=-1)
            reuse_qkv = all(
                rotated.dtype == projected.dtype
                and rotated.is_set_to(projected)
                for rotated, projected in zip((q, k, v), projected_qkv))
        if reuse_qkv:
            q, k, v = qkv, None, None
        else:
            q, k, v = self.convert_qkv(q, k, v)

        output = self.forward_impl(
            q=q,
            k=k,
            v=v,
            attn_metadata=attn_metadata,
            attention_mask=PredefinedAttentionMask.FULL,
            attention_window_size=None,
            attention_mask_data=None,
            mrope_config=None,
            attention_sinks=None,
        )
        attn_output = self.o_proj(output, layer_idx=self.layer_idx)
        return attn_output


class Qwen2_5_VLMLP(GatedMLP):

    def __init__(self, model_config: ModelConfig[PretrainedConfig],
                 layer_idx: int):
        config = model_config.pretrained_config.vision_config
        super().__init__(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bias=True,
            activation=F.silu,
            dtype=model_config.pretrained_config.torch_dtype,
            config=model_config,
            layer_idx=layer_idx,
        )


class Qwen2_5_VLVisionBlock(torch.nn.Module):

    def __init__(self, model_config: ModelConfig[PretrainedConfig],
                 layer_idx: int):
        super().__init__()
        config = model_config.pretrained_config.vision_config
        self.norm1 = RMSNorm(
            hidden_size=config.hidden_size,
            eps=model_config.pretrained_config.text_config.rms_norm_eps,
            dtype=model_config.pretrained_config.torch_dtype)
        self.norm2 = RMSNorm(
            hidden_size=config.hidden_size,
            eps=model_config.pretrained_config.text_config.rms_norm_eps,
            dtype=model_config.pretrained_config.torch_dtype)
        self.attn = Qwen2_5_VLVisionAttention(model_config, layer_idx)
        self.mlp = Qwen2_5_VLMLP(model_config, layer_idx)

    @torch.inference_mode()
    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        position_ids: Optional[torch.IntTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        # Collapse the post-attn residual add into `norm2`'s residual path
        # (`RMSNorm.forward` with `residual=` uses the FlashInfer
        # `fused_add_rmsnorm` kernel). Saves one `add<c10::BFloat16>`
        # launch per vision block (= 32 launches per executor iter at
        # full-batch).
        x_attn = self.attn(
            hidden_states=self.norm1(hidden_states),
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        x_fused_norm, residual = self.norm2(hidden_states, residual=x_attn)
        return residual + self.mlp(x_fused_norm)


class Qwen2_5_VLPatchMerger(torch.nn.Module):

    def __init__(self,
                 model_config: ModelConfig[PretrainedConfig],
                 spatial_merge_size: int = 2) -> None:
        super().__init__()
        config = model_config.pretrained_config.vision_config
        dim = config.out_hidden_size
        context_dim = config.hidden_size
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = RMSNorm(
            hidden_size=context_dim,
            eps=model_config.pretrained_config.text_config.rms_norm_eps,
            dtype=model_config.pretrained_config.torch_dtype)
        self.mlp = torch.nn.Sequential(
            Linear(in_features=self.hidden_size,
                   out_features=self.hidden_size,
                   bias=True,
                   dtype=model_config.pretrained_config.torch_dtype,
                   mapping=model_config.mapping,
                   tensor_parallel_mode=TensorParallelMode.COLUMN,
                   allreduce_strategy=model_config.allreduce_strategy),
            torch.nn.GELU(),
            Linear(in_features=self.hidden_size,
                   out_features=dim,
                   bias=True,
                   dtype=model_config.pretrained_config.torch_dtype,
                   mapping=model_config.mapping,
                   tensor_parallel_mode=TensorParallelMode.ROW,
                   allreduce_strategy=model_config.allreduce_strategy),
        )

    @torch.inference_mode()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.ln_q(hidden_states)
        hidden_states = hidden_states.view(-1, self.hidden_size)
        hidden_states = self.mlp(hidden_states)
        return hidden_states


class Qwen2_5_VisionModel(torch.nn.Module, MultimodalEncoderMixin):

    def __init__(self, model_config: ModelConfig[PretrainedConfig]):
        super().__init__()
        self.model_config = model_config
        self.config = self.model_config.pretrained_config.vision_config

        self.spatial_merge_size = self.config.spatial_merge_size
        self.patch_size = self.config.patch_size
        self.fullatt_block_indexes = self.config.fullatt_block_indexes
        self.window_size = self.config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=self.config.patch_size,
            temporal_patch_size=self.config.temporal_patch_size,
            in_channels=self.config.in_channels,
            embed_dim=self.config.hidden_size,
        )

        text_config = getattr(model_config.pretrained_config, "text_config",
                              model_config.pretrained_config)
        self.config.max_position_embeddings = text_config.max_position_embeddings
        self.config.partial_rotary_factor = 0.5
        self.head_dim = self.config.hidden_size // self.config.num_heads
        self.pos_embd_params = PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gpt_neox,
            rope=RopeParams.from_config(self.config),
        )
        self.rotary_pos_emb = RotaryEmbedding(
            self.pos_embd_params.rope,
            head_dim=self.head_dim,
            is_neox=self.pos_embd_params.is_neox,
        )

        self.blocks = torch.nn.ModuleList([
            Qwen2_5_VLVisionBlock(model_config, layer_idx=layer_idx)
            for layer_idx in range(self.config.depth)
        ])
        self.merger = Qwen2_5_VLPatchMerger(self.model_config, )
        self.metadata_cls = get_attention_backend(
            self.model_config.attn_backend).Metadata
        self.full_attn_metadata: Optional[AttentionMetadata] = None
        self.window_attn_metadata: Optional[AttentionMetadata] = None
        self.set_attn_max_seq_len(self.model_config.max_num_tokens)
        # Pre-allocated `arange` for the vision block's `rope_position_ids`;
        # per-call code slices `[:seq_len]` instead of a fresh `(seq_len,) int32`
        # + H->D copy. Sized by `setup_attn_metadata` (engine-driven); `forward`
        # grows it on the rare miss above the budget.
        self.register_buffer("_rope_position_ids_buffer",
                             None,
                             persistent=False)

    def setup_attn_metadata(
        self,
        max_num_tokens: int,
        attention_metadata_capacity: Optional[Dict[str, int]] = None,
    ) -> None:
        # Override: Qwen2/2.5-VL uses two metadata objects (full + window
        # attention) instead of the mixin's single ``attn_metadata``.
        #
        capacities = (
            attention_metadata_capacity
            if attention_metadata_capacity is not None else
            self.get_encoder_attention_metadata_capacity(max_num_tokens))
        kwargs = dict(max_num_tokens=max_num_tokens, kv_cache_manager=None)
        self.full_attn_metadata = self.metadata_cls(
            max_num_requests=capacities["full_attention"], **kwargs)
        self.window_attn_metadata = self.metadata_cls(
            max_num_requests=capacities["window_attention"], **kwargs)
        self.set_attn_max_seq_len(max_num_tokens)
        # Size the vision-block ``rope_position_ids`` scratch to the encoder
        # token budget; ``forward`` grows it on the rare miss above the budget.
        self._rope_position_ids_buffer = torch.arange(max_num_tokens,
                                                      dtype=torch.int32,
                                                      device=self.device)

    def set_attn_max_seq_len(self, max_seq_len: int) -> None:
        if max_seq_len <= 0:
            raise ValueError(
                f"Qwen VL vision attention max_seq_len must be positive, got {max_seq_len}"
            )
        self._full_attn_max_seq_len = max_seq_len
        vit_merger_window_size = (self.window_size // self.spatial_merge_size //
                                  self.patch_size)
        self._window_attn_max_seq_len = min(
            self._full_attn_max_seq_len,
            vit_merger_window_size**2 * self.spatial_merge_unit)

    def get_encoder_attention_metadata_capacity(
            self, max_num_tokens: int) -> Dict[str, int]:
        """Conservatively bound Qwen sequences without processor geometry.

        One atomic video item can expand to multiple temporal and
        window-attention sequences. The normal model-engine path injects the
        tighter live-processor bound into :meth:`setup_attn_metadata` instead.
        """
        max_num_sequences = max(1, max_num_tokens // self.spatial_merge_unit)
        return {
            "full_attention": max_num_sequences,
            "window_attention": max_num_sequences,
        }

    def get_rotary_pos_emb_window_data(
        self, grid_rows: List[List[int]]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor],
               List[int]]:
        window_index_id = 0
        rotary_pos_emb_cos: List[torch.Tensor] = []
        rotary_pos_emb_sin: List[torch.Tensor] = []
        window_indices: List[torch.Tensor] = []
        window_seq_lens: List[int] = []
        for row in grid_rows:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            llm_h = h // self.spatial_merge_size
            llm_w = w // self.spatial_merge_size
            (cos_thw, sin_thw, window_index_thw,
             window_seq_lens_thw) = self.get_rope_and_window_index_by_thw(
                 t, h, w)

            window_indices.append(window_index_thw + window_index_id)
            window_index_id += t * llm_h * llm_w

            rotary_pos_emb_cos.append(cos_thw)
            rotary_pos_emb_sin.append(sin_thw)

            window_seq_lens.extend(window_seq_lens_thw)

        return (rotary_pos_emb_cos, rotary_pos_emb_sin, window_indices,
                window_seq_lens)

    def get_window_index_by_thw(self, grid_t: int, grid_h: int,
                                grid_w: int) -> Tuple[torch.Tensor, List[int]]:
        vit_merger_window_size = (self.window_size // self.spatial_merge_size //
                                  self.patch_size)
        llm_grid_h = grid_h // self.spatial_merge_size
        llm_grid_w = grid_w // self.spatial_merge_size
        index = torch.arange(grid_t * llm_grid_h * llm_grid_w,
                             dtype=torch.long).reshape(grid_t, llm_grid_h,
                                                       llm_grid_w)
        pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
        pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
        num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
        num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
        index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", PAD_INDEX)
        index_padded = index_padded.reshape(
            grid_t,
            num_windows_h,
            vit_merger_window_size,
            num_windows_w,
            vit_merger_window_size,
        )
        index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
            grid_t,
            num_windows_h * num_windows_w,
            vit_merger_window_size,
            vit_merger_window_size,
        )
        seqlens = (index_padded != PAD_INDEX).sum([2, 3]).reshape(-1)
        index_padded = index_padded.reshape(-1)
        index_new = index_padded[index_padded != PAD_INDEX]
        seqlens = seqlens * self.spatial_merge_unit
        return index_new, seqlens.tolist()

    @lru_cache(maxsize=1024)  # noqa: B019
    def get_rope_and_window_index_by_thw(
        self, t: int, h: int, w: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        """GPU (cos_thw, sin_thw); CPU (window_index_thw, seq_lens_thw).

        Cached per `(t, h, w)`. pos_ids and window_index are built on CPU,
        then moved to device once per unique tile. The gather
        (`cos[pos_ids]`) and window reorder
        (`cos_thw[window_index_thw_dev]`) run on device, so the cached
        cos/sin tensors are already-on-device -- `forward`'s `torch.cat`
        on them is a device-side cat with no H->D transfer. `window_index`
        stays on CPU because `forward` cats all per-tile window_index
        tensors and ships them with a single H->D transfer.

        GPU memory cost (measured on H200, `head_dim=80`,
        `rotary_cos_sin` fp32; cos_thw and sin_thw each shape
        `(t*h*w, 2*head_dim)` after gather+flatten+window reorder):

          ============================  =======  =========
          tile (t, h, w)                tokens   per entry
          ============================  =======  =========
          (1, 16, 16)  -- 224**2          256      160 KB
          (1, 32, 32)  -- 448**2         1024      640 KB
          (1, 48, 48)  -- 672**2         2304     1.41 MB
          (1, 64, 64)  -- 1024**2        4096     2.50 MB
          (8, 32, 32)  -- 8-frame 448    8192     5.00 MB
          ============================  =======  =========

        Per-token cost is 640 bytes (= 2 (cos, sin) x 80 (head_dim) x 4
        bytes fp32). Typical production VLM serving has 10-30 unique tile
        shapes, so the cache settles around 10-20 MB. `maxsize=1024` is
        a safety cap; reaching it requires >1024 distinct (t, h, w).
        """
        hpos_ids = torch.arange(h, dtype=torch.long).unsqueeze(1).expand(-1, w)
        wpos_ids = torch.arange(w, dtype=torch.long).unsqueeze(0).expand(h, -1)
        hpos_ids = (hpos_ids.reshape(h // self.spatial_merge_size,
                                     self.spatial_merge_size,
                                     w // self.spatial_merge_size,
                                     self.spatial_merge_size).permute(
                                         0, 2, 1, 3).flatten())
        wpos_ids = (wpos_ids.reshape(h // self.spatial_merge_size,
                                     self.spatial_merge_size,
                                     w // self.spatial_merge_size,
                                     self.spatial_merge_size).permute(
                                         0, 2, 1, 3).flatten())
        pos_ids = torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1)

        # Pos_ids -> device for the freq_table gather. rotary_cos_sin is
        # created on CUDA in RopeParams.create_rope_const_params; this is
        # the one H->D copy per unique (t, h, w). `async_tensor_h2d` is
        # the project-wide helper that guarantees pinned-host + async DMA
        # (a bare `.to(..., non_blocking=True)` on pageable memory
        # silently degrades to a staging copy).
        device = self.rotary_pos_emb.rotary_cos_sin.device
        pos_ids_dev = async_tensor_h2d(pos_ids,
                                       dtype=pos_ids.dtype,
                                       device=device)
        max_grid_size = max(h, w)
        cos_sin = self.rotary_pos_emb.rotary_cos_sin[:max_grid_size]
        cos, sin = cos_sin[:, 0, :], cos_sin[:, 1, :]
        cos_flattened = cos[pos_ids_dev].flatten(1)
        sin_flattened = sin[pos_ids_dev].flatten(1)

        cos_thw = cos_flattened.reshape(
            cos_flattened.shape[0] // self.spatial_merge_unit,
            self.spatial_merge_unit,
            -1,
        )
        sin_thw = sin_flattened.reshape(
            sin_flattened.shape[0] // self.spatial_merge_unit,
            self.spatial_merge_unit,
            -1,
        )

        window_index_thw, seq_lens_thw = self.get_window_index_by_thw(t, h, w)
        # Device-side window reorder; cached cos/sin stay on device. Same
        # pinned-host + async DMA pattern as the pos_ids transfer above.
        window_index_thw_dev = async_tensor_h2d(window_index_thw,
                                                dtype=window_index_thw.dtype,
                                                device=device)
        cos_thw = cos_thw[window_index_thw_dev, :, :].reshape(
            -1, cos_thw.shape[-1])
        sin_thw = sin_thw[window_index_thw_dev, :, :].reshape(
            -1, sin_thw.shape[-1])

        # Cast once (per cached (t, h, w)) to the vision-tower dtype so the
        # per-block `cos.to(dtype=q.dtype)` cast in `apply_rope` becomes
        # a no-op on the hot path.
        target_dtype = (
            self.model_config.pretrained_config.vision_config.torch_dtype
            if hasattr(self.model_config.pretrained_config.vision_config,
                       "torch_dtype") else
            self.model_config.pretrained_config.torch_dtype)
        cos_thw = cos_thw.to(target_dtype)
        sin_thw = sin_thw.to(target_dtype)

        return cos_thw, sin_thw, window_index_thw, tuple(seq_lens_thw)

    def prepare_attn_metadata(self,
                              seq_lens: List[int],
                              attn_metadata: Optional[AttentionMetadata] = None,
                              *,
                              max_seq_len: int) -> AttentionMetadata:
        if attn_metadata is None:
            raise RuntimeError(
                "Vision encoder AttentionMetadata is not initialized. "
                "It must be set up before the encoder forward runs.")
        # Inline encoding can batch more image and video segments than the
        # item scheduler's startup capacity.
        num_segments = len(seq_lens)
        if (num_segments > attn_metadata.max_num_requests
                and not attn_metadata.is_cuda_graph):
            token_capacity = max(attn_metadata.max_num_tokens, sum(seq_lens))
            attn_metadata = self.metadata_cls(max_num_requests=num_segments,
                                              max_num_tokens=token_capacity,
                                              kv_cache_manager=None)
        return _prepare_qwen_vl_vision_attn_metadata(seq_lens,
                                                     attn_metadata,
                                                     max_seq_len=max_seq_len)

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor,
                **kwargs) -> torch.Tensor:

        # `patch_embed.proj` is a Conv3d with kernel_size == stride == one
        # patch, and each row of `pixel_values` is one flattened patch, so the
        # convolution is exactly a linear projection with the same weight and
        # bias. Run it as a GEMM, which is much faster than the Conv3d kernel.
        patch_weight = self.patch_embed.proj.weight
        hidden_states = F.linear(
            pixel_values.reshape(-1, patch_weight[0].numel()).to(
                patch_weight.dtype),
            patch_weight.flatten(1),
            self.patch_embed.proj.bias,
        )

        seq_len, _ = hidden_states.size()
        grid_rows = grid_thw.tolist()

        (rotary_pos_emb_cos, rotary_pos_emb_sin, window_indices,
         window_seq_lens) = self.get_rotary_pos_emb_window_data(grid_rows)

        # cos/sin are already device tensors -- get_rope_and_window_index_by_thw
        # caches them on `self.rotary_pos_emb.rotary_cos_sin.device`, so the
        # cat runs on device with no H->D transfer.
        cos = torch.cat(rotary_pos_emb_cos)
        sin = torch.cat(rotary_pos_emb_sin)
        position_embeddings = (cos, sin)

        # window_index is built per tile on CPU (lru_cached). The cat
        # result is a fresh pageable tensor, so route the H->D copy
        # through async_tensor_h2d to land it on a pinned host buffer
        # first -- otherwise `non_blocking=True` silently stages.
        window_index = async_tensor_h2d(torch.cat(window_indices),
                                        dtype=torch.long,
                                        device=self.device)

        # window_index is a permutation: it maps original token order ->
        # window order. Its inverse permutation is exactly argsort(window_index),
        # which torch implements as a fused gpu sort rather than the
        # alloc + scatter pair the previous code used.
        reverse_indices = torch.argsort(window_index)

        # Pre-allocated 0..seq_len-1 positions (sized in setup_attn_metadata);
        # slice instead of a fresh arange + H->D copy per forward.
        if (self._rope_position_ids_buffer is None
                or seq_len > self._rope_position_ids_buffer.numel()):
            self._rope_position_ids_buffer = torch.arange(seq_len,
                                                          dtype=torch.int32,
                                                          device=self.device)
        rope_position_ids = self._rope_position_ids_buffer[:seq_len]
        seq_lens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2],
                                           grid_thw[:, 0]).tolist()

        hidden_states = hidden_states.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states = hidden_states[window_index, :, :].reshape(seq_len, -1)

        self.full_attn_metadata = self.prepare_attn_metadata(
            seq_lens,
            self.full_attn_metadata,
            max_seq_len=self._full_attn_max_seq_len)
        self.window_attn_metadata = self.prepare_attn_metadata(
            window_seq_lens,
            self.window_attn_metadata,
            max_seq_len=self._window_attn_max_seq_len)

        for layer_num, block in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                attn_metadata = self.full_attn_metadata
            else:
                attn_metadata = self.window_attn_metadata
            hidden_states = block(
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                position_embeddings=position_embeddings,
                position_ids=rope_position_ids,
            )
        hidden_states = self.merger(hidden_states)
        hidden_states = hidden_states[reverse_indices, :]

        return hidden_states


def _qwen_vision_item_partitions(
    param: MultimodalParams,
    modality: str,
) -> dict[str, MultimodalItemPartition] | None:
    if modality not in ("image", "video"):
        return None
    metadata = param.item_metadata
    if metadata is not None and modality in metadata.input_partitions:
        return metadata.input_partitions[modality]
    return _qwen_vision_input_partitions(param.multimodal_data, modality,
                                         metadata)


def _qwen_vision_input_partitions(
    multimodal_data: dict[str, Any],
    modality: str,
    metadata: MultimodalItemMetadata | None,
) -> dict[str, MultimodalItemPartition]:
    """Declare patch packing once on the producer, with a legacy fallback."""
    pixel_key, grid_key = (("pixel_values",
                            "image_grid_thw") if modality == "image" else
                           ("pixel_values_videos", "video_grid_thw"))
    grids = multimodal_data[modality][grid_key]
    if metadata is not None and metadata.encoder_token_lengths is not None:
        costs = {
            index: cost
            for (item_modality, index), cost in zip(
                metadata.item_refs, metadata.encoder_token_lengths, strict=True)
            if item_modality == modality
        }
        patch_counts = tuple(costs[i] for i in range(grids.shape[0]))
    else:
        patch_counts = tuple(t * h * w for t, h, w in grids.tolist())
    return {
        pixel_key: MultimodalItemPartition.packed(patch_counts),
        grid_key: MultimodalItemPartition.batched(),
        "second_per_grid_ts": MultimodalItemPartition.batched(),
        "vision_normalization": MultimodalItemPartition.shared(),
    }


def _check_mrope_positions_fit_int32(position_ids: torch.Tensor) -> None:
    """Reject mRoPE positions the int32 delta and position buffers cannot hold.

    A video time scale moves positions independently of the token count.
    """
    if position_ids.numel() and (int(position_ids.min()) < 0 or int(
            position_ids.max()) > torch.iinfo(torch.int32).max):
        raise ValueError(
            "Qwen mRoPE positions do not fit int32; check the video time scale")


def _check_prompt_mrope_positions_fit_table(request: "LlmRequest",
                                            text_config: Any) -> None:
    """Reject a request whose prompt mRoPE positions are outside the rotary table.

    A video time scale moves positions independently of the token count, so
    max_seq_len does not bound them, and the rotary lookup would index past
    the table. ``text_config`` is the engine's config, which includes
    model_kwargs and sizes the table. A generation-only request was checked
    by its prefill worker.
    """
    if request.is_generation_only_request:
        return
    mrope_config = (request.py_multimodal_data or {}).get("mrope_config") or {}
    positions = mrope_config.get("mrope_position_ids")
    if not isinstance(positions, torch.Tensor) or not positions.numel():
        return
    table_size = getattr(text_config, "max_position_embeddings", None)
    if not isinstance(table_size, int):
        return
    lowest, highest = (int(value) for value in torch.aminmax(positions))
    if lowest < 0 or highest >= table_size:
        raise ValueError(
            f"mRoPE positions [{lowest}, {highest}] of the prompt are outside "
            f"the model's rotary table [0, {table_size}); check the video time "
            "scale (second_per_grid_ts) or shorten the prompt")


class Qwen2VLModelBase(PreTrainedModel, MultimodalModelMixin):

    # mRoPE positions of prompt-embedding rows are text positions.
    supports_prompt_embeds = True

    def prompt_embeds_config_unsupported_reason(self) -> Optional[str]:
        """Refuse what the language model refuses."""
        return prompt_embeds_unsupported_reason(self.llm)

    supported_encoder_attention_backends = {
        "vision": frozenset({"VANILLA", "TRTLLM", "FLASHINFER"})
    }

    supports_mm_encoder_item_scheduling = True
    supports_multimodal_breakable_cuda_graph = True
    supports_mm_encoder_data_parallel = True

    @property
    def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:
        return getattr(self.mm_encoder, "mm_encoder_groups", ())

    def get_multimodal_item_partitions(
        self,
        param: MultimodalParams,
        modality: str,
    ) -> dict[str, MultimodalItemPartition] | None:
        return _qwen_vision_item_partitions(param, modality)

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        *args,
        **kwargs,
    ) -> None:
        self.original_arch = model_config.pretrained_config.architectures[0]

        # NOTE: Setting disable_fuse_rope to True to do mrope fusion in the model engine by pre-computing rotary_cos_sin in the model engine
        disable_fuse_rope = kwargs.get('disable_fuse_rope', False)
        model_config.pretrained_config.disable_fuse_rope = disable_fuse_rope
        # Checkpoints set tie_word_embeddings only at the top level, but the LM
        # is built from text_config, which lacks it in transformers>=5.
        text_config = getattr(model_config.pretrained_config, 'text_config',
                              None)
        if text_config is not None:
            text_config.tie_word_embeddings = (
                model_config.pretrained_config.tie_word_embeddings)
        # In transformers 5.x, rope_scaling is a property that reads
        # rope_parameters, which may not exist on Qwen2_5_VLConfig.
        # Use getattr to safely check and initialize.
        rope_scaling = getattr(model_config.pretrained_config, 'rope_scaling',
                               None)
        if rope_scaling is None or not isinstance(rope_scaling, dict):
            rope_scaling = {}
            model_config.pretrained_config.rope_scaling = rope_scaling
        rope_scaling['type'] = 'mrope'
        config = model_config.pretrained_config

        self._supports_sdpa = True
        super().__init__(config)

        self.model_config = model_config
        self.config = model_config.pretrained_config

        if model_config.attn_backend != 'TRTLLM':
            raise ValueError("Qwen2/2.5-VL only supports TRTLLM backend now")
        if not disable_fuse_rope:
            self.init_mrope_embedding(model_config)
            # Extra slot is reserved for CUDA graph / warmup dummy requests.
            max_mrope_delta_slots = (
                model_config.max_num_tokens * model_config.mapping.pp_size + 1)
            self.register_buffer('mrope_position_deltas_cache',
                                 torch.zeros(max_mrope_delta_slots,
                                             dtype=torch.int32,
                                             device='cuda'),
                                 persistent=False)
            rotary_dim = self.rotary_emb.rotary_cos_sin.shape[-1]
            self.register_buffer(
                'mrope_rotary_cos_sin_workspace',
                torch.empty((1, model_config.max_num_tokens * rotary_dim * 2),
                            dtype=torch.float32,
                            device='cuda'),
                persistent=False)

        llm_model_config = model_config.deepcopy_with_shared_extra_attrs()
        text_config = getattr(llm_model_config.pretrained_config, 'text_config',
                              None)
        if text_config is not None:
            llm_model_config.pretrained_config = text_config
        llm_model_config.pretrained_config.disable_fuse_rope = disable_fuse_rope
        llm_model_config.pretrained_config.architectures = ["Qwen2ForCausalLM"]
        self.llm = AutoModelForCausalLM.from_config(llm_model_config)

        # A worker without an encoder gets attached embeddings.
        if not model_config.disable_mm_encoder:
            mm_encoder_config = make_multimodal_encoder_model_config(
                model_config)
            self.mm_encoder = Qwen2VisionModelBase(
                mm_encoder_config, kwargs.get('vision_model_class', None))
        else:
            self.mm_encoder = None

        # Surface the in-vocab image / vision / video placeholder IDs to the
        # ``runners.prepare_multimodal_indices`` so it selects the
        # ``torch.isin`` predicate. Filter out None — some Qwen2-VL variants
        # only define a subset of these.
        _mm_ids = [
            tid for tid in (
                getattr(self.config, 'image_token_id', None),
                getattr(self.config, 'vision_token_id', None),
                getattr(self.config, 'video_token_id', None),
            ) if tid is not None
        ]
        self._mm_token_ids = torch.tensor(_mm_ids, dtype=torch.int32)

    @property
    def mm_token_ids(self) -> torch.Tensor:
        return self._mm_token_ids

    @property
    def text_embedding_layer(self):
        return self.llm.model.embed_tokens

    @property
    def embedding_dim(self) -> int:
        return self.text_embedding_layer.embedding_dim

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.text_embedding_layer.weight.dtype

    def init_mrope_embedding(self, model_config: ModelConfig[PretrainedConfig]):
        config = model_config.pretrained_config
        # For VL configs (Qwen2_5_VLConfig), hidden_size etc. live in
        # text_config. Use text_config for RoPE params if available.
        rope_config = getattr(config, 'text_config', config)
        # mrope_section may be in text_config.rope_scaling for VL configs
        rope_scaling_for_mrope = getattr(rope_config, 'rope_scaling',
                                         None) or {}
        mrope_section = rope_scaling_for_mrope.get('mrope_section', None)
        pos_embd_params = PositionalEmbeddingParams(
            type=PositionEmbeddingType.from_string(
                rope_config.rope_scaling["type"]),
            rope=RopeParams.from_config(rope_config),
            mrope_section=mrope_section)
        self.rotary_emb = MRotaryEmbedding(
            pos_embd_params.rope,
            head_dim=rope_config.hidden_size // rope_config.num_attention_heads,
            is_neox=pos_embd_params.is_neox,
            mrope_section=pos_embd_params.mrope_section,
        ).to('cuda')

    def load_weights(self, weights, weight_mapper: BaseWeightMapper):
        pass

    @property
    def vocab_size_padded(self) -> int:
        return self.llm.vocab_size_padded

    def infer_max_seq_len(self) -> int:
        return self.llm.infer_max_seq_len()

    def validate_request(self, request: "LlmRequest") -> None:
        """Bound prompt mRoPE positions by the engine's rotary table."""
        _check_prompt_mrope_positions_fit_table(
            request, getattr(self.config, "text_config", self.config))

    def prepare_breakable_cuda_graph_inputs(
            self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return _pad_qwen_vl_mrope_deltas(
            super().prepare_breakable_cuda_graph_inputs(inputs))

    def breakable_cuda_graph_input_buffers(self) -> tuple[torch.Tensor, ...]:
        if hasattr(self, 'mrope_rotary_cos_sin_workspace'):
            return (self.mrope_rotary_cos_sin_workspace, )
        return ()

    def encode_multimodal_inputs(self,
                                 multimodal_params: List[MultimodalParams],
                                 **encoder_kwargs: Any) -> torch.Tensor:
        """Encode this local batch of vision inputs."""
        return _encode_per_modality_tower(self, self.mm_encoder.forward,
                                          ("image", "video"), multimodal_params)

    def apply_llm_torch_compile(self, *, backend: Any, fullgraph: bool) -> None:
        # TODO: Move this hook to MultimodalModelMixin once multimodal models
        # consistently expose an LLM compile contract.
        """Compile only the LLM decoder; the vision encoder stays eager."""
        self.llm.model = torch.compile(self.llm.model,
                                       backend=backend,
                                       fullgraph=fullgraph)

    @nvtx_range("Qwen2.5-VL prepare_mrope_config")
    def prepare_mrope_config(
            self,
            multimodal_params: List[MultimodalParams],
            num_generation_requests: int,
            position_ids: torch.Tensor,
            mrope_delta_write_seq_slots: Optional[torch.Tensor] = None,
            mrope_delta_read_seq_slots: Optional[torch.Tensor] = None):
        return _prepare_qwen_vl_mrope_config(
            multimodal_params=multimodal_params,
            num_generation_requests=num_generation_requests,
            position_ids=position_ids,
            rotary_emb=self.rotary_emb,
            mrope_position_deltas_cache=self.mrope_position_deltas_cache,
            mrope_rotary_cos_sin_workspace=self.mrope_rotary_cos_sin_workspace,
            mrope_delta_write_seq_slots=mrope_delta_write_seq_slots,
            mrope_delta_read_seq_slots=mrope_delta_read_seq_slots)

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        input_embeds: Optional[torch.Tensor] = None,
        return_context_logits: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """
        VLM forward logic with inflight batching support.
        """
        num_context_requests, num_generation_requests = (
            attn_metadata.num_contexts, attn_metadata.num_generations)

        multimodal_params = kwargs.get("multimodal_params", [])
        mm_embeds = []
        mrope_config = {}
        # `multimodal_params` holds one entry per request that carried any
        # multimodal data, context entries first, followed by the generation
        # entries that only seed the MRoPE delta cache. The slice bounds the
        # scan to the context prefix; `_get_requests_with_mm_data` is what
        # actually selects the entries with encoder input, so this does not
        # rely on the entries lining up with the context requests.
        if num_context_requests > 0:
            mm_multimodal_params = self._get_requests_with_mm_data(
                multimodal_params[:num_context_requests])
        else:
            mm_multimodal_params = []
        if len(mm_multimodal_params) > 0:
            # Local encoder present: raw pixels/videos become embeddings here.
            if self.mm_encoder is not None:
                mm_embeds = _get_per_modality_tower_embeddings(
                    self,
                    encoder_forward_fn=self._run_multimodal_encoder,
                    multimodal_params=mm_multimodal_params)
            elif not getattr(self, "support_mm_disagg", False):
                raise NotImplementedError(
                    "Qwen2VLModel does not support disaggregated inference yet. Please unset "
                    "the TLLM_MULTIMODAL_DISAGGREGATED environment variable, or set it to '0'."
                )
            # E/P prefill: encoder already ran; use attached embeddings.
            else:
                mm_embeds = get_attached_multimodal_embeddings(
                    mm_multimodal_params)
            mm_embeds = find_input_mm_embeds(mm_embeds, mm_multimodal_params)

        if not self.model_config.pretrained_config.disable_fuse_rope:
            mrope_config = self.prepare_mrope_config(
                multimodal_params,
                num_generation_requests,
                position_ids,
                mrope_delta_write_seq_slots=kwargs.get(
                    "mrope_delta_write_seq_slots"),
                mrope_delta_read_seq_slots=kwargs.get(
                    "mrope_delta_read_seq_slots"))

        raw_input_ids = input_ids
        input_ids, input_embeds = fuse_input_embeds(
            self.llm.model.embed_tokens,
            input_ids,
            mm_embeds,
            mm_token_ids=self.mm_token_ids,
            mm_token_indices=kwargs.get("mm_token_indices"),
            text_token_indices=kwargs.get("text_token_indices"),
        )
        prompt_embeds_overlay = kwargs.get("prompt_embeds_overlay")
        if prompt_embeds_overlay is not None:
            input_embeds = apply_prompt_embeds_overlay(
                self.llm.model.embed_tokens, raw_input_ids, input_embeds,
                prompt_embeds_overlay)
            input_ids = None
        output_prob = self.llm.forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=input_embeds,
            return_context_logits=return_context_logits,
            mrope_config=mrope_config)

        logger.debug(f'output shape: {output_prob.shape}')
        return output_prob

    def _get_requests_with_mm_data(self, multimodal_params):
        mm_multimodal_params = []
        for multimodal_param in multimodal_params:
            data = multimodal_param.multimodal_data
            if (
                    # The first 2 conditions check whether there is input on which inference should be run.
                    data.get("image", {}).get("pixel_values") is not None or
                    data.get("video", {}).get("pixel_values_videos") is not None
                    # This condition corresponds to when the embeddings are already populated, as is e.g.
                    # the case in EPD disagg in the prefill worker.
                    or data.get("multimodal_embedding") is not None):
                mm_multimodal_params.append(multimodal_param)

        return mm_multimodal_params


@register_vision_encoder(Qwen2VisionModelBase,
                         vlm_base_model=Qwen2VisionTransformerPretrainedModel)
@register_auto_model("Qwen2VLForConditionalGeneration")
@register_input_processor(
    Qwen2VLInputProcessorBase,
    model_type="qwen2_vl",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={
            "image": "<|vision_start|><|image_pad|><|vision_end|>",
            "video": "<|vision_start|><|video_pad|><|vision_end|>"
        },
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.STRING,
    ))
class Qwen2VLModel(Qwen2VLModelBase):

    supported_encoder_attention_backends = {"vision": frozenset()}

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args,
                 **kwargs):
        # NOTE: Since Qwen2-VL is outdated model, we leave it as HF implementation.
        kwargs['vision_model_class'] = Qwen2VisionTransformerPretrainedModel
        super().__init__(model_config, *args, **kwargs)

    @property
    def multimodal_data_device_paths(self) -> List[str]:
        return [
            "image.pixel_values", "image.image_grid_thw",
            "video.pixel_values_videos", "video.video_grid_thw",
            "multimodal_embedding", "mrope_config.mrope_position_ids",
            "mrope_config.mrope_position_deltas"
        ]

    def load_weights(self, weights, weight_mapper: BaseWeightMapper):
        if self.mm_encoder is not None:
            self.mm_encoder.load_weights(weights)

        self.llm.load_weights(weights, weight_mapper)


class Qwen2_5VLInputProcessorBase(Qwen2VLInputProcessorBase):

    exports_attachable_metadata = True
    vision_weight_prefixes = ("model.visual.", "visual.")

    def build_disagg_prefill_multimodal_inputs(
        self,
        inputs: TextPrompt,
        mm_handles: List[Dict[str, Any]],
        *,
        mm_hashes: list[list[int]] | None = None,
    ) -> tuple[list[int], MultimodalParams]:
        """
        Build disaggregated prefill inputs from multimodal embedding handles.

        Args:
            inputs: Text prompt input container. Must contain a non-empty prompt string.
            mm_handles: List of multimodal embedding handles.
            mm_hashes: Optional prompt-ordered hashes for KV-cache reuse.

        Returns:
            Expanded token IDs and common multimodal params containing
            prompt layout, item metadata, and embedding handles.
        """
        text_prompt = inputs.get("prompt")
        if not text_prompt:
            raise ValueError("Text prompt is required but not provided")

        if not isinstance(mm_handles, list):
            raise TypeError("mm_handles must be a list")

        expected_hidden_size = self.config.text_config.hidden_size
        for i, mm_handle in enumerate(mm_handles):
            hidden_size = mm_handle['tensor_size'][1]
            if hidden_size != expected_hidden_size:
                raise RuntimeError(
                    f"Multimodal embedding {i} hidden size {hidden_size} must match model hidden size {expected_hidden_size}"
                )
        input_ids = self.tokenizer(text_prompt,
                                   return_tensors="pt").input_ids[0]

        image_token_index = self.config.image_token_id

        image_mask = input_ids == image_token_index
        image_positions = torch.where(image_mask)[0]
        num_images = len(image_positions)
        assert num_images == len(
            mm_handles), "Number of images must match number of mm_handles"
        total_mm_tokens = sum(mm_handle["tensor_size"][0]
                              for mm_handle in mm_handles)
        final_length = len(input_ids) - num_images + total_mm_tokens
        # Create output tensor
        expanded_ids = torch.empty(final_length, dtype=input_ids.dtype)
        # Use the in-vocab image_token_id as the placeholder repeated mm_token_num
        # times, so the model engine can locate mm positions via
        # ``torch.isin(input_ids, mm_token_ids)`` without the legacy OOV remap.
        placeholder_id = image_token_index

        # Fill the expanded sequence
        write_pos = 0
        image_cnt = 0
        mm_token_length = []
        mm_token_offsets = []
        for read_pos in range(len(input_ids)):
            if input_ids[read_pos] == image_token_index:
                # Replace with placeholder id
                mm_token_num = mm_handles[image_cnt]["tensor_size"][0]
                expanded_ids[write_pos:write_pos + mm_token_num] = \
                    placeholder_id
                mm_token_offsets.append(write_pos)
                mm_token_length.append(mm_token_num)
                write_pos += mm_token_num
                image_cnt += 1
            else:
                # Copy text token as-is
                expanded_ids[write_pos] = input_ids[read_pos]
                write_pos += 1

        assert write_pos == final_length, f"Write position mismatch: {write_pos} != {final_length}"
        assert mm_token_length[-1] + mm_token_offsets[
            -1] <= final_length, f"mm_token_length[-1] + mm_token_offsets[-1] ({mm_token_length[-1] + mm_token_offsets[-1]}) should be less than or equal to final_length ({final_length})"
        return expanded_ids.to(
            torch.int32).tolist(), MultimodalParams.from_embeddings(
                mm_handles,
                MultimodalItemMetadata(
                    [("image", i) for i in range(len(mm_handles))],
                    output_embedding_lengths=[
                        handle["tensor_size"][0] for handle in mm_handles
                    ],
                ),
                multimodal_hashes=mm_hashes,
                multimodal_lengths=mm_token_length,
                multimodal_positions=mm_token_offsets,
                multimodal_item_run_cu_offsets=list(
                    range(len(mm_token_length) + 1)),
                multimodal_run_positions=mm_token_offsets,
                multimodal_run_lengths=mm_token_length,
            )


@support_multimodal_disaggregated
@register_vision_encoder(Qwen2VisionModelBase,
                         vlm_base_model=Qwen2_5_VisionModel)
@register_auto_model("Qwen2_5_VLForConditionalGeneration")
@register_input_processor(
    Qwen2_5VLInputProcessorBase,
    model_type="qwen2_5_vl",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={
            "image": "<|vision_start|><|image_pad|><|vision_end|>",
            "video": "<|vision_start|><|video_pad|><|vision_end|>"
        },
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.STRING,
    ))
class Qwen2_5_VLModel(Qwen2VLModelBase):

    supported_encoder_attention_backends = Qwen2VLModelBase.supported_encoder_attention_backends

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args,
                 **kwargs):
        kwargs['vision_model_class'] = Qwen2_5_VisionModel
        kwargs['disable_fuse_rope'] = kwargs.get(
            'disable_fuse_rope',
            False)  # TODO: Make this ModelConfig's argument
        super().__init__(model_config, *args, **kwargs)

    @property
    def multimodal_data_device_paths(self) -> List[str]:
        return [
            "image.pixel_values", "video.pixel_values_videos",
            "multimodal_embedding", "mrope_config.mrope_position_ids",
            "mrope_config.mrope_position_deltas"
        ]

    def load_weights(self, weights, weight_mapper: BaseWeightMapper):
        if isinstance(weight_mapper, Qwen2VLHfWeightMapper):
            weights = weight_mapper.preprocess_weights(weights)

        if self.mm_encoder is not None:
            self.mm_encoder.load_weights(weights)

        self.llm.load_weights(weights)
