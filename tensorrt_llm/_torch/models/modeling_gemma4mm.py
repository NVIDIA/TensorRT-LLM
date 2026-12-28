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
"""Gemma4 multimodal model: multimodal embedder, input processor,
and the Gemma4ForConditionalGeneration wrapper.

Vision tower is native TRT-LLM (``modeling_gemma4_vision.py``); audio tower
is native TRT-LLM (``modeling_gemma4_audio.py``). Both replace the previous
``AutoModel.from_config()`` HF fallback (requires transformers>=5.5.0).
"""

import dataclasses
import math
from collections.abc import Mapping
from itertools import accumulate
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import transformers
from packaging.version import Version
from torch import nn

from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache

from ..._utils import nvtx_range
from ...inputs import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
    ContentFormat,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    TextPrompt,
    register_input_processor,
)
from ...inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
    validate_multimodal_output_lengths,
)
from ...inputs.tokenization import MediaTokenizer
from ...inputs.video import VideoFrameSampler, prepare_video_inputs
from ...logger import logger
from ...sampling_params import SamplingParams
from ..modules.linear import Linear
from ..peft.lora.ownership import DecoderLoraOwner
from .modeling_gemma4 import Gemma4ForCausalLM
from .modeling_gemma4_audio import Gemma4AudioModel
from .modeling_gemma4_vision import Gemma4VisionModel
from .modeling_multimodal_mixin import (
    EncoderCachePartition,
    EncoderGroup,
    MultimodalModelMixin,
    PreparedLlmInputs,
    encode_multimodal_by_groups,
    make_multimodal_encoder_model_config,
)
from .modeling_multimodal_utils import (
    _MULTIMODAL_ENV_NAME,
    VisionNormalization,
    _is_mm_disagg,
    normalize_vision_pixels,
    vision_normalization_from_processor,
)
from .modeling_utils import ModelConfig, filter_weights, register_auto_model

if TYPE_CHECKING:
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4AudioConfig,
        Gemma4VisionConfig,
    )

    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

_MIN_TRANSFORMERS_FOR_GEMMA4 = "5.5.0"
if Version(transformers.__version__) < Version(_MIN_TRANSFORMERS_FOR_GEMMA4):
    raise ImportError(
        f"Gemma4 requires transformers>={_MIN_TRANSFORMERS_FOR_GEMMA4}, "
        f"but found transformers=={transformers.__version__}. "
        f"Please upgrade: pip install 'transformers>={_MIN_TRANSFORMERS_FOR_GEMMA4}'"
    )

from transformers import (  # noqa: E402
    AutoTokenizer,
    Gemma4Config,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.models.gemma4.image_processing_gemma4 import (  # noqa: E402
    get_aspect_ratio_preserving_size,
)


class RMSNormNoScale(nn.Module):
    """RMSNorm without learnable scale (for multimodal embedder pre-projection)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.pow(x.float().pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return normed.type_as(x)


# ---------------------------------------------------------------------------
# Multimodal embedder
# ---------------------------------------------------------------------------


class Gemma4MultimodalEmbedder(nn.Module):
    """Projects tower outputs into LM embedding space.

    Architecture (matching HF Gemma4MultimodalEmbedder):
        embedding_pre_projection_norm (RMSNorm, no learnable scale)
        -> embedding_projection (Linear, no bias)

    Only ``embedding_projection.weight`` exists in the checkpoint
    because the norm has no learnable parameters (with_scale=False).
    """

    def __init__(
        self,
        mm_hidden_size: int,
        text_hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
        mapping=None,
    ):
        super().__init__()
        self.embedding_pre_projection_norm = RMSNormNoScale(mm_hidden_size, eps=eps)
        self.embedding_projection = Linear(
            in_features=mm_hidden_size,
            out_features=text_hidden_size,
            bias=False,
            dtype=dtype,
            mapping=mapping,
        )

    def load_weights(self, weights: Dict):
        proj_weight = weights.get("embedding_projection.weight")
        if proj_weight is not None:
            self.embedding_projection.weight.data.copy_(proj_weight)

    @torch.inference_mode()
    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        normed = self.embedding_pre_projection_norm(inputs_embeds)
        return self.embedding_projection(normed)


def _normalize_audio_inputs(audios, target_sr: int = 16000):
    """Normalize multimodal audio payloads for the Gemma4 feature extractor.

    The TRT-LLM multimodal input loader stores audio as ``(waveform, sr)``
    tuples (from ``soundfile.read``); callers may also pass bare numpy or
    torch arrays.  The Gemma4 feature extractor wants a list of 1-D numpy
    float32 waveforms at its configured ``sampling_rate`` (16 kHz).

    Steps applied per entry:
    1. Strip the sampling-rate component of ``(array, sr)`` tuples.
    2. Convert torch tensors to numpy.
    3. Downmix multi-channel audio to mono by averaging channels.
    4. Resample to ``target_sr`` if the source rate differs and is known.
    """
    normalized = []
    for a in audios:
        src_sr = None
        if isinstance(a, tuple) and len(a) == 2:
            a, src_sr = a
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
        arr = np.asarray(a)
        # Channels can appear as last or first axis depending on the loader.
        if arr.ndim == 2:
            # soundfile returns (samples, channels); librosa/torchaudio
            # sometimes return (channels, samples).
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            arr = arr.mean(axis=1)
        elif arr.ndim > 2:
            arr = arr.reshape(-1)
        arr = arr.astype(np.float32, copy=False)
        if src_sr is not None and src_sr != target_sr:
            try:
                import scipy.signal as sps

                # Rational resample for simple ratios; fallback to polyphase
                # resample_poly for arbitrary ratios.
                gcd = np.gcd(int(src_sr), int(target_sr))
                up = int(target_sr // gcd)
                down = int(src_sr // gcd)
                arr = sps.resample_poly(arr, up, down).astype(np.float32, copy=False)
            except ImportError:
                # Fallback: naive linear interp (accuracy is lower but the
                # audio path is still functional).
                target_len = int(arr.size * target_sr / src_sr)
                arr = np.interp(
                    np.linspace(0, arr.size - 1, target_len), np.arange(arr.size), arr
                ).astype(np.float32)
        normalized.append(arr)
    return normalized


# The audio tower's two stride-2 subsampling convolutions keep every fourth mel frame.
_AUDIO_SUBSAMPLING_FACTOR = 4


def _padded_patches_per_frame(processor) -> int:
    """Return the patch count a Gemma4 image or video processor pads every image or frame to."""
    return int(processor.max_soft_tokens) * int(processor.pooling_kernel_size) ** 2


# ---------------------------------------------------------------------------
# Input processor
# ---------------------------------------------------------------------------


def _gemma4_input_partitions(
    multimodal_data: dict[str, Any],
    metadata: MultimodalItemMetadata,
) -> dict[str, dict[str, MultimodalItemPartition]]:
    """Declare item-major inputs and the packed frame spans of whole videos."""
    partitions = {}
    for modality, fields in (
        ("image", ("pixel_values", "image_position_ids", "image_seq_lens")),
        ("video", ("pixel_values", "image_position_ids", "image_seq_lens")),
        ("audio", ("audio_features", "audio_features_mask")),
    ):
        data = multimodal_data.get(modality)
        if not isinstance(data, dict):
            continue
        item_count = sum(m == modality for m, _ in metadata.item_refs)
        frame_counts = data.get("num_frames") if modality == "video" else None
        item_lengths = tuple(frame_counts) if frame_counts is not None else None
        field_count = sum(item_lengths) if item_lengths is not None else item_count
        value = data.get(fields[0])
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == field_count:
            modality_partitions = {}
            for name in fields:
                value = data.get(name)
                if value is None:
                    continue
                if isinstance(value, torch.Tensor):
                    size = value.shape[0] if value.ndim > 0 else None
                elif isinstance(value, (list, tuple)):
                    size = len(value)
                else:
                    size = None
                if size != field_count:
                    raise ValueError(
                        f"{modality}.{name} must have {field_count} entries on its leading axis"
                    )
                modality_partitions[name] = (
                    MultimodalItemPartition.packed(item_lengths)
                    if item_lengths is not None
                    else MultimodalItemPartition.batched()
                )
            if frame_counts is not None:
                modality_partitions["num_frames"] = MultimodalItemPartition.batched()
            if "vision_normalization" in data:
                modality_partitions["vision_normalization"] = MultimodalItemPartition.shared()
            partitions[modality] = modality_partitions
    return partitions


class _Gemma4MediaTokenizer(MediaTokenizer):
    # A model turn can contain multiple tool calls and responses.
    _markers = (
        "<|turn>",
        "<|tool_call>",
        "<|tool_response>",
        "<|image>",
        "<image|>",
        "<|audio>",
        "<audio|>",
    )
    _media_markers = _markers[3:]

    @staticmethod
    def _supports(processor: "transformers.ProcessorMixin") -> bool:
        return (
            type(processor) is transformers.Gemma4Processor
            and type(getattr(processor, "tokenizer", None)) is transformers.GemmaTokenizer
        )

    @staticmethod
    def _supports_backend(tokenizer: "transformers.PreTrainedTokenizerFast") -> bool:
        from tokenizers.normalizers import Replace
        from tokenizers.pre_tokenizers import Split

        # Both operations act on the text between isolated markers.
        backend = tokenizer.backend_tokenizer
        return isinstance(backend.normalizer, Replace) and isinstance(backend.pre_tokenizer, Split)

    @staticmethod
    def _supports_output(tokenizer: "transformers.PreTrainedTokenizerFast") -> bool:
        from tokenizers.processors import TemplateProcessing

        # A template can repeat the input even if it adds no special tokens.
        post = tokenizer.backend_tokenizer.post_processor
        identity = TemplateProcessing(single="$A", pair="$A:0 $B:1")
        return tokenizer.pad_token_id is not None and (
            post is None or post.__getstate__() == identity.__getstate__()
        )

    def _try_encode(
        self, prompt: str, kwargs: dict[str, Any]
    ) -> "transformers.BatchEncoding | None":
        side = kwargs.get("padding_side", "left")
        if (
            len(prompt) >= self._min_chars
            and kwargs.get("padding") is True
            and isinstance(side, str)
            and side in ("left", "right")
            and kwargs.keys() <= {"text", "padding", "padding_side"}
        ):
            return transformers.BatchEncoding(self._encode(prompt))
        return None


class Gemma4InputProcessor(BaseMultimodalInputProcessor, BaseMultimodalDummyInputsBuilder):
    """Preprocesses image inputs for Gemma4.

    Tries to use the HF ``Gemma4Processor`` if available in the installed
    transformers; otherwise falls back to manual tokenization + image
    processing using the image processor saved in the model directory.
    """

    supports_tokenization_cache = True
    media_tokenizer = _Gemma4MediaTokenizer

    # Default class-level fallback. Real value computed per-instance below
    # from text_config.use_bidirectional_attention. Only 26B/31B set
    # use_bidirectional_attention="vision" — their image blocks need intact
    # bidirectional attention. E2B/E4B set None (fully causal) — audio (and
    # image, when present) can be split across chunks safely.
    mm_bidirectional_blocks = False

    # The checkpoint's HF sampler, also for Gemma 4 Unified.
    video_frame_sampler = VideoFrameSampler()

    @property
    def supported_modalities(self) -> frozenset[str]:
        modalities = super().supported_modalities
        config = getattr(self, "config", None)
        if getattr(config, "vision_config", None) is None:
            modalities -= {"image", "video"}
        if getattr(config, "audio_config", None) is None:
            modalities -= {"audio"}
        return modalities

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: AutoTokenizer,
        trust_remote_code: bool = True,
        enable_tokenization_cache: bool = False,
        **kwargs,
    ):
        super().__init__(
            model_path=model_path,
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            enable_tokenization_cache=enable_tokenization_cache,
            **kwargs,
        )
        self._config = config
        self._tokenizer = tokenizer
        self._model_path = model_path
        self._dtype = getattr(config, "torch_dtype", torch.bfloat16)

        # Per-instance bidir gate. text_config.use_bidirectional_attention is
        # "vision" on 26B/31B, None on E2B/E4B. Read once here so the V2
        # scheduler's chunk-alignment only engages on variants that actually
        # need it — avoids livelock on E4B audio (causal, 451-token blocks
        # would otherwise exceed max_num_tokens).
        text_cfg = getattr(config, "text_config", config)
        self.mm_bidirectional_blocks = (
            getattr(text_cfg, "use_bidirectional_attention", None) == "vision"
        )

        self._processor = None
        try:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=trust_remote_code,
                use_fast=self.use_fast,
            )
        except Exception:
            logger.warning(
                "Could not load AutoProcessor for Gemma4. "
                "Image preprocessing will use manual fallback."
            )

        if self._processor is not None:
            self._init_media_tokenization_cache(self._processor)

        self._image_processor = None
        if self._processor is not None and hasattr(self._processor, "image_processor"):
            self._image_processor = self._processor.image_processor
        elif self._processor is None:
            try:
                from transformers import AutoImageProcessor

                self._image_processor = AutoImageProcessor.from_pretrained(
                    model_path, trust_remote_code=trust_remote_code
                )
            except Exception:
                logger.warning("Could not load image processor for Gemma4.")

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
    def processor(self):
        return self._processor

    def get_vocab_size(self) -> Optional[int]:
        # Gemma4Config exposes vocab_size only on text_config; the base class
        # default also calls tokenizer.vocab_size which raises
        # NotImplementedError on transformers>=5.5 base PreTrainedTokenizerBase.
        text_config = getattr(self._config, "text_config", self._config)
        vocab_size = getattr(text_config, "vocab_size", None)
        if vocab_size is not None:
            return int(vocab_size)
        return super().get_vocab_size()

    def get_mm_token_ids(self) -> Optional[torch.Tensor]:
        # Gemma4 image/audio/video soft-token IDs (e.g. 258880/258881/258884)
        # live INSIDE text_config.vocab_size (262144), so the base-class
        # fallback `input_ids >= vocab_size` in `_compute_mm_masks` would mark
        # zero MM positions, producing an all-zero embed_mask cumsum and
        # making chunked-prefill drop every MM embedding row. HF's
        # `Gemma4Processor` does not expose `mm_token_ids` either, so we
        # build the list from the config here.
        ids = []
        for name in ("image_token_id", "audio_token_id", "video_token_id"):
            tid = getattr(self._config, name, None)
            if tid is not None:
                ids.append(int(tid))
        if not ids:
            raise RuntimeError(
                "Gemma4 config missing image_token_id/audio_token_id/video_token_id "
                "at the top level. Falling back to the base-class "
                "`input_ids >= vocab_size` heuristic would mark zero MM positions "
                "(soft-token IDs live inside text_config.vocab_size), silently "
                "dropping every MM embedding row in chunked prefill."
            )
        return torch.tensor(ids, dtype=torch.int32)

    def get_num_tokens_per_audio(self, *, audio, **kwargs) -> int:
        # Gemma4 audio token count is dynamic: HF Gemma4Processor inserts
        # placeholders via _compute_audio_num_tokens(waveform, sampling_rate),
        # which mirrors the audio encoder's mel-frame + 2x SSCP-conv stride
        # math and caps at audio_seq_length (=750, the 30s window). HF's
        # `_get_num_multimodal_tokens` evaluates the formula at
        # `feature_extractor.sampling_rate` (16 kHz), so the predicted count
        # must use the post-resample length. Run the same
        # `_normalize_audio_inputs` step that the prompt-side `_preprocess`
        # path applies (mono downmix + scipy.signal.resample_poly to 16 kHz)
        # so the predictor and the actual placeholder count agree exactly.
        target_sr = self.processor.feature_extractor.sampling_rate
        normalized = _normalize_audio_inputs([audio], target_sr=target_sr)
        n_samples = len(normalized[0])
        return self.get_num_multimodal_tokens(audio_lengths=[n_samples])["num_audio_tokens"][0]

    def get_num_tokens_per_video(self, *, video, num_frames: int | None = None, **kwargs) -> int:
        # Gemma4 uses different token geometry for images and video frames, so the base class's
        # image-based fallback overestimates video tokens.
        # We therefore mirror the video processor's resize and patch-grid arithmetic without
        # materializing the processed pixels a second time.
        frames = getattr(video, "frames", video)
        if len(frames) == 0:
            raise ValueError("Got an empty frame list for a Gemma4 video input.")

        first_frame = frames[0]
        # MediaIO represents individual torch frames as CHW and NumPy frames as HWC, while PIL
        # reports `size` as (width, height).
        if isinstance(first_frame, torch.Tensor):
            height, width = (int(size) for size in first_frame.shape[-2:])
        elif isinstance(first_frame, np.ndarray):
            height, width = (int(size) for size in first_frame.shape[:2])
        else:
            width, height = first_frame.size

        video_processor = self._processor.video_processor
        patch_size = int(video_processor.patch_size)
        pooling_kernel_size = int(video_processor.pooling_kernel_size)
        if video_processor.do_resize:
            height, width = get_aspect_ratio_preserving_size(
                height=height,
                width=width,
                patch_size=patch_size,
                max_patches=int(video_processor.max_soft_tokens) * pooling_kernel_size**2,
                pooling_kernel_size=pooling_kernel_size,
            )

        tokens_per_frame = (height // patch_size // pooling_kernel_size) * (
            width // patch_size // pooling_kernel_size
        )
        return (len(frames) if num_frames is None else num_frames) * tokens_per_frame

    @property
    def _video_processor(self):
        return getattr(self._processor, "video_processor", None)

    def _audio_tokens_per_item(self) -> Optional[int]:
        """Return the largest subsampled frame count of one audio clip, if the model takes audio."""
        if getattr(self.config, "audio_config", None) is None:
            return None
        audio_seq_length = getattr(self._processor, "audio_seq_length", None)
        return None if audio_seq_length is None else int(audio_seq_length)

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        """Return one encoder item per image, video, or audio clip.

        An item costs its padded encoder input, because the vision tower's per-image tensors grow
        with the padded patch count rather than the valid one. It yields one embedding row per
        pooled soft token, or per subsampled audio frame, that covers valid input.
        """
        prepared = super().get_mm_item_metadata(prompt_token_ids, multimodal_data, mm_item_order)
        modalities = [
            modality
            for modality in ("image", "video", "audio")
            if isinstance(multimodal_data.get(modality), dict)
        ]
        if not modalities:
            return prepared
        if len(modalities) > 1:
            raise ValueError(
                "Gemma4 requests containing multiple multimodal input types are not supported."
            )
        modality = modalities[0]
        if modality == "audio":
            encoder_token_lengths, output_embedding_lengths = self._audio_item_lengths(
                multimodal_data[modality]
            )
        else:
            encoder_token_lengths, output_embedding_lengths = self._vision_item_lengths(
                multimodal_data[modality]
            )
        if mm_item_order:
            item_refs = [(entry["modality"], entry["index"]) for entry in mm_item_order]
        elif prepared is not None:
            item_refs = prepared.item_refs
        else:
            item_refs = [(modality, item_idx) for item_idx in range(len(encoder_token_lengths))]
        metadata = MultimodalItemMetadata(
            item_refs=item_refs,
            encoder_token_lengths=[encoder_token_lengths[i] for _, i in item_refs],
            output_embedding_lengths=[output_embedding_lengths[i] for _, i in item_refs],
            input_partitions=prepared.input_partitions if prepared is not None else None,
        )
        metadata.input_partitions.update(_gemma4_input_partitions(multimodal_data, metadata))
        return metadata

    def _vision_item_lengths(
        self, modality_data: Dict[str, Any], *, pooling_area: int | None = None
    ) -> Tuple[List[int], List[int]]:
        """Return the patch cost and soft-token count of every image or video.

        An image is one frame. A video is the run of frames that its ``num_frames`` entry declares,
        since frames are flattened video by video into ``pixel_values``.
        """
        pixel_values = modality_data["pixel_values"]
        total_frames, patches_per_frame = (int(size) for size in pixel_values.shape[:2])
        seq_lens = modality_data.get("image_seq_lens")
        if seq_lens is None:
            position_ids = modality_data.get("image_position_ids")
            seq_lens = (
                [patches_per_frame] * total_frames
                if position_ids is None
                else (position_ids != -1).all(dim=-1).sum(dim=-1).tolist()
            )
        frames_per_item = modality_data.get("num_frames") or [1] * total_frames
        if len(seq_lens) != total_frames or sum(frames_per_item) != total_frames:
            raise ValueError(
                f"Gemma4 vision input has {total_frames} frames, but declares "
                f"{len(seq_lens)} frame lengths and {sum(frames_per_item)} frames across its items"
            )
        if pooling_area is None:
            pooling_area = int(self.config.vision_config.pooling_kernel_size) ** 2
        if any(int(seq_len) % pooling_area for seq_len in seq_lens):
            raise ValueError(
                f"Processed Gemma4 frames must hold a multiple of {pooling_area} valid patches"
            )
        frame_starts = list(accumulate(frames_per_item, initial=0))
        encoder_token_lengths = [item_frames * patches_per_frame for item_frames in frames_per_item]
        output_embedding_lengths = [
            sum(int(seq_len) for seq_len in seq_lens[start:end]) // pooling_area
            for start, end in zip(frame_starts, frame_starts[1:])
        ]
        return encoder_token_lengths, output_embedding_lengths

    @staticmethod
    def _audio_item_lengths(modality_data: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        """Return the subsampled frame cost and valid output frame count of every audio clip."""
        audio_features = modality_data["audio_features"]
        num_clips, num_mel_frames = (int(size) for size in audio_features.shape[:2])
        # Every clip is padded to the longest clip in the request.
        encoder_tokens = len(range(0, num_mel_frames, _AUDIO_SUBSAMPLING_FACTOR))
        mask = modality_data.get("audio_features_mask")
        output_embedding_lengths = (
            [encoder_tokens] * num_clips
            if mask is None
            else mask[:, ::_AUDIO_SUBSAMPLING_FACTOR].bool().sum(dim=-1).tolist()
        )
        return [encoder_tokens] * num_clips, output_embedding_lengths

    def get_mm_max_tokens_per_item(
        self, max_num_encoder_tokens: int | None = None
    ) -> dict[str, int]:
        """Report the largest legal encoder item of each modality.

        Every image and video frame is padded to its processor's patch count, so all images cost
        the same. The video processor's ``num_frames`` bounds a video at startup, and sampling
        reduces a complete clip to that count. Under a token budget, a video holds as many frames
        as fit, even beyond that default: an already sampled clip, or one with sampling disabled,
        keeps every delivered frame, and admission checks only the budget.
        """
        max_tokens_per_item: dict[str, int] = {}
        if self._image_processor is not None:
            image_tokens = _padded_patches_per_frame(self._image_processor)
            if max_num_encoder_tokens is None or image_tokens <= max_num_encoder_tokens:
                max_tokens_per_item["image"] = image_tokens
        video_processor = self._video_processor
        if video_processor is not None:
            frame_tokens = _padded_patches_per_frame(video_processor)
            if max_num_encoder_tokens is None:
                num_frames = int(video_processor.num_frames)
            else:
                num_frames = max_num_encoder_tokens // frame_tokens
            if num_frames > 0:
                max_tokens_per_item["video"] = num_frames * frame_tokens
        audio_tokens = self._audio_tokens_per_item()
        if audio_tokens is not None and (
            max_num_encoder_tokens is None or audio_tokens <= max_num_encoder_tokens
        ):
            max_tokens_per_item["audio"] = audio_tokens
        return max_tokens_per_item

    def get_max_mm_encoder_output_embeddings(self, max_num_encoder_tokens: int) -> int:
        """Bound the embedding rows of one encoder iteration.

        A vision item yields at most one row per pooling kernel of its padded patches. An audio clip
        yields at most one row per subsampled frame, which is its whole cost.
        """
        if self._audio_tokens_per_item() is not None:
            return max_num_encoder_tokens
        return max_num_encoder_tokens // int(self.config.vision_config.pooling_kernel_size) ** 2

    def get_mm_encoder_attention_metadata_capacity(
        self, max_num_tokens: int
    ) -> Optional[Dict[str, int]]:
        """Bound vision attention sequences: one per image or video frame, each fully padded."""
        frame_tokens = [
            _padded_patches_per_frame(processor)
            for processor in (self._image_processor, self._video_processor)
            if processor is not None
        ]
        if not frame_tokens:
            return None
        return {"attention": max(1, max_num_tokens // min(frame_tokens))}

    def get_dummy_mm_data(
        self,
        *,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Build the profiler-selected items at their largest legal size.

        Every patch slot of a dummy image or video frame is valid, the most work it can carry.
        """
        if max_num_encoder_tokens <= 0:
            raise ValueError("max_num_encoder_tokens must be positive")
        unsupported_modalities = set(mm_counts) - {"image", "video", "audio"}
        if unsupported_modalities:
            raise ValueError(
                f"Gemma4 cannot build dummy data for modalities {sorted(unsupported_modalities)}"
            )
        max_tokens_per_item = self.get_mm_max_tokens_per_item(max_num_encoder_tokens)
        dtype = dtype or self.dtype
        mm_data: dict[str, Any] = {}
        total_tokens = 0
        for modality, num_items in mm_counts.items():
            if num_items < 0:
                raise ValueError(
                    f"Multimodal item counts must be nonnegative; got {num_items} for {modality}"
                )
            if num_items == 0:
                continue
            item_tokens = max_tokens_per_item.get(modality)
            if item_tokens is None:
                raise ValueError(
                    f"Gemma4 {modality} dummy does not fit within "
                    f"max_num_encoder_tokens={max_num_encoder_tokens}"
                )
            total_tokens += num_items * item_tokens
            if total_tokens > max_num_encoder_tokens:
                raise ValueError(
                    "Requested multimodal dummy items exceed "
                    f"max_num_encoder_tokens={max_num_encoder_tokens}"
                )
            if modality == "image":
                mm_data["image"] = self._dummy_vision_data(
                    self._image_processor, num_items, dtype=dtype
                )
            elif modality == "video":
                num_frames = item_tokens // _padded_patches_per_frame(self._video_processor)
                video_data = self._dummy_vision_data(
                    self._video_processor, num_items * num_frames, dtype=dtype
                )
                video_data["num_frames"] = [num_frames] * num_items
                mm_data["video"] = video_data
            else:
                num_mel_frames = item_tokens * _AUDIO_SUBSAMPLING_FACTOR
                feature_size = int(self._processor.feature_extractor.feature_size)
                mm_data["audio"] = {
                    "audio_features": torch.zeros(
                        num_items, num_mel_frames, feature_size, dtype=dtype
                    ),
                    "audio_features_mask": torch.ones(num_items, num_mel_frames, dtype=torch.bool),
                }
        # The startup profiler selects one modality per encoder call.
        if len(mm_data) == 1:
            mm_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = self.get_mm_item_metadata([], mm_data)
        return mm_data

    @staticmethod
    def _dummy_vision_data(processor, num_frames: int, *, dtype: torch.dtype) -> dict[str, Any]:
        """Build ``num_frames`` images or video frames with every patch slot valid."""
        patch_size = int(processor.patch_size)
        pooling_kernel_size = int(processor.pooling_kernel_size)
        max_soft_tokens = int(processor.max_soft_tokens)
        # Lay the soft tokens out on the most square grid, then expand each one into its pooling
        # kernel of patches.
        grid_rows = max(
            rows
            for rows in range(1, math.isqrt(max_soft_tokens) + 1)
            if max_soft_tokens % rows == 0
        )
        patch_rows = grid_rows * pooling_kernel_size
        patch_cols = max_soft_tokens // grid_rows * pooling_kernel_size
        num_patches = patch_rows * patch_cols
        # Row-major (x, y) patch coordinates, matching the HF processors.
        y, x = torch.meshgrid(torch.arange(patch_rows), torch.arange(patch_cols), indexing="ij")
        position_ids = torch.stack((x, y), dim=-1).reshape(1, num_patches, 2)
        return {
            "pixel_values": torch.zeros(num_frames, num_patches, 3 * patch_size**2, dtype=dtype),
            "image_position_ids": position_ids.expand(num_frames, -1, -1).contiguous(),
            "image_seq_lens": [num_patches] * num_frames,
        }

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def _get_vision_normalization(self, images, processor) -> VisionNormalization | None:
        """Describe exact device normalization for RGB uint8 processor inputs."""
        if not getattr(self, "_vision_gpu_normalize", False):
            return None
        return vision_normalization_from_processor(images, processor, self.dtype)

    @nvtx_range("[MM] preprocess")
    def _preprocess(self, inputs, *, allow_device_normalize: bool = True):
        text_prompt = inputs.get("prompt")
        mm_data = inputs.get("multi_modal_data", {})
        allowed_keys = {"image", "audio", "video"}
        unknown = set(mm_data) - allowed_keys if mm_data else set()
        if unknown:
            raise KeyError(
                f"Gemma4 multi_modal_data only supports {sorted(allowed_keys)}, "
                f"got unknown keys {sorted(unknown)}."
            )

        images = mm_data.get("image")
        audios = mm_data.get("audio")
        videos = mm_data.get("video")
        pixel_values = None
        image_position_ids = None
        pixel_values_videos = None
        video_position_ids = None
        video_frame_counts = []
        input_features = None
        input_features_mask = None
        vision_normalizations: dict[str, VisionNormalization] = {}
        # The lookup table is built from the processor's own settings. Rather than check whether
        # request mm_processor_kwargs are compatible with it, requests that set any (and
        # mixed-modality requests) keep host normalization.
        device_normalize = (
            allow_device_normalize
            and not inputs.get("mm_processor_kwargs")
            and sum(data is not None for data in (images, audios, videos)) == 1
        )
        if images is not None and device_normalize:
            normalization = self._get_vision_normalization(images, self._image_processor)
            if normalization is not None:
                vision_normalizations["image"] = normalization

        # ---------------------------------------------------------------
        # Video pre-processing (manual path).
        #
        # Calling the unified ``Gemma4Processor`` with ``videos=`` currently
        # fails strict typed-dict validation in transformers 5.5.x
        # ("merged_typed_dict.__init__() got an unexpected keyword argument
        # 'video_sizes'"). Bypass it: call the underlying ``video_processor``
        # directly, then expand the ``<|video|>`` placeholder in the text
        # the way ``Gemma4Processor`` would have, before the regular text /
        # image / audio path runs.
        # ---------------------------------------------------------------
        if (
            videos is not None
            and self._processor is not None
            and hasattr(self._processor, "video_processor")
        ):
            import re

            decoded, prepared = prepare_video_inputs(
                videos,
                inputs.get("mm_processor_kwargs") or {},
                self._video_processor,
                self.video_frame_sampler,
            )
            video_frame_counts = [len(frames) for frames in decoded]
            norm_videos = []
            for frames in decoded:
                if len(frames) == 0:
                    raise ValueError("Got an empty frame list for a Gemma4 video input.")
                if isinstance(frames[0], torch.Tensor):
                    from torchvision.transforms.functional import to_pil_image

                    frames = [to_pil_image(f.cpu()) for f in frames]
                norm_videos.append(list(frames))

            metadata = prepared.get("videos_kwargs", prepared)["video_metadata"]
            video_kwargs = {}
            if device_normalize:
                normalization = self._get_vision_normalization(
                    [frame for frames in norm_videos for frame in frames], self._video_processor
                )
                if normalization is not None:
                    vision_normalizations["video"] = normalization
                    video_kwargs = {"do_rescale": False, "do_normalize": False}
            video_token = getattr(self._processor, "video_token", "<|video|>")
            boi_token = getattr(self._processor, "boi_token", "<start_of_image>")
            eoi_token = getattr(self._processor, "eoi_token", "<end_of_image>")
            replacements = []
            pixels, positions = [], []
            # The unified processor stacks clips, so process clips of different lengths separately.
            for frames, record in zip(norm_videos, metadata):
                video_out = self._video_processor(
                    videos=[frames],
                    video_metadata=[record],
                    do_sample_frames=False,
                    return_metadata=True,
                    **video_kwargs,
                )
                # Keep [frames, patches, features] with or without a leading video axis.
                pixels.append(video_out["pixel_values_videos"].flatten(end_dim=-3))
                positions.append(video_out["video_position_ids"].flatten(end_dim=-3))
                n_tokens = video_out["num_soft_tokens_per_video"][0]
                source = video_out["video_metadata"][0]
                if source.fps is None:
                    source.fps = 24
                ts_strs = [f"{int(s // 60):02d}:{int(s % 60):02d}" for s in source.timestamps]
                replacements.append(
                    " ".join(f"{t} {boi_token}{video_token * n_tokens}{eoi_token}" for t in ts_strs)
                )
            pixel_values_videos = pixels[0] if len(pixels) == 1 else torch.cat(pixels)
            video_position_ids = positions[0] if len(positions) == 1 else torch.cat(positions)
            replacements_iter = iter(replacements)
            text_prompt = re.sub(
                re.escape(video_token),
                lambda _: next(replacements_iter),
                text_prompt,
            )

        # If video is the only modality, skip self._processor (which fails
        # validation on the installed transformers when its video_processor
        # has been touched in the same process) and tokenize directly via
        # ``self._tokenizer``. The ``<|video|>`` placeholder has already
        # been expanded into the proper soft-token sequence above.
        if videos is not None and images is None and audios is None:
            ids = self._tokenizer(text_prompt, return_tensors="pt")["input_ids"]
            input_ids = ids
        elif self._processor is not None and (images is not None or audios is not None):
            do_rescale = self._image_processor.do_rescale
            if images is not None and isinstance(images[0], torch.Tensor):
                do_rescale = False
            proc_kwargs = dict(text=text_prompt, return_tensors="pt")
            if images is not None:
                proc_kwargs["images"] = images
                proc_kwargs["do_rescale"] = do_rescale
                if "image" in vision_normalizations:
                    proc_kwargs.update(do_rescale=False, do_normalize=False)
            if audios is not None:
                # ``load_audio`` returns ``(array, sampling_rate)`` tuples; the
                # Gemma4 processor's feature extractor only wants the raw 1-D
                # waveform array, so strip the sampling rate and normalize the
                # data to ``np.float32``.
                norm_audios = _normalize_audio_inputs(
                    audios,
                    target_sr=getattr(self._processor.feature_extractor, "sampling_rate", 16000),
                )
                proc_kwargs["audio"] = norm_audios
            proc_out = self._processor(**proc_kwargs).to(dtype=self.dtype)
            input_ids = proc_out["input_ids"]
            pixel_values = proc_out.get("pixel_values")
            image_position_ids = proc_out.get("image_position_ids")
            input_features = proc_out.get("input_features")
            input_features_mask = proc_out.get("input_features_mask")
        else:
            input_ids = self._tokenizer(
                text_prompt,
                return_tensors="pt",
            )["input_ids"]
            if images is not None and self._image_processor is not None:
                image_kwargs = (
                    {"do_rescale": False, "do_normalize": False}
                    if "image" in vision_normalizations
                    else {}
                )
                img_out = self._image_processor(images=images, return_tensors="pt", **image_kwargs)
                pixel_values = img_out.get("pixel_values")
                if pixel_values is not None and "image" not in vision_normalizations:
                    pixel_values = pixel_values.to(dtype=self.dtype)
                image_position_ids = img_out.get("image_position_ids")
            if (
                audios is not None
                and self._processor is not None
                and hasattr(self._processor, "feature_extractor")
            ):
                norm_audios = _normalize_audio_inputs(
                    audios,
                    target_sr=getattr(self._processor.feature_extractor, "sampling_rate", 16000),
                )
                af = self._processor.feature_extractor(norm_audios, return_tensors="pt")
                input_features = af.get("input_features")
                input_features_mask = af.get("input_features_mask")
                if input_features is not None:
                    input_features = input_features.to(dtype=self.dtype)

        if any(
            modality in vision_normalizations and pixels is not None and pixels.dtype != torch.uint8
            for modality, pixels in (("image", pixel_values), ("video", pixel_values_videos))
        ):
            return self._preprocess(inputs, allow_device_normalize=False)

        # Cast video features to model dtype.
        if pixel_values_videos is not None and "video" not in vision_normalizations:
            pixel_values_videos = pixel_values_videos.to(dtype=self.dtype)
        return (
            input_ids,
            pixel_values,
            image_position_ids,
            input_features,
            input_features_mask,
            pixel_values_videos,
            video_position_ids,
            video_frame_counts,
            vision_normalizations,
        )

    @torch.inference_mode()
    def call_with_text_prompt(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        (
            input_ids,
            pixel_values,
            image_position_ids,
            input_features,
            input_features_mask,
            pixel_values_videos,
            video_position_ids,
            video_frame_counts,
            vision_normalizations,
        ) = self._preprocess(inputs)
        mm_inner: Dict = {}
        if pixel_values is not None:
            image_data: Dict = {"pixel_values": pixel_values}
            if "image" in vision_normalizations:
                image_data["vision_normalization"] = vision_normalizations["image"]
            if image_position_ids is not None:
                image_data["image_position_ids"] = image_position_ids
                # Per-image valid-patch count, captured CPU-side from the
                # ``-1`` padding sentinels in ``image_position_ids`` while
                # both tensors are still host-resident (the processor runs
                # on CPU; the executor pipeline moves them to GPU later).
                # Persisting this as a ``List[int]`` lets the vision tower
                # populate ``attn_metadata.prompt_lens`` directly without
                # the ``valid.sum(-1).cpu()`` GPU→CPU sync each forward.
                image_data["image_seq_lens"] = [
                    int(s) for s in (image_position_ids != -1).all(dim=-1).sum(dim=-1).tolist()
                ]
            mm_inner["image"] = image_data
        if input_features is not None:
            audio_data: Dict = {"audio_features": input_features}
            if input_features_mask is not None:
                audio_data["audio_features_mask"] = input_features_mask
            mm_inner["audio"] = audio_data
        if pixel_values_videos is not None:
            vp = video_position_ids
            video_data: Dict = {
                "pixel_values": pixel_values_videos,
                "num_frames": video_frame_counts,
            }
            if "video" in vision_normalizations:
                video_data["vision_normalization"] = vision_normalizations["video"]
            if vp is not None:
                video_data["image_position_ids"] = vp
                # See image branch above: CPU-side per-frame valid-patch count
                # avoids the GPU→CPU sync inside the vision tower per forward.
                video_data["image_seq_lens"] = [
                    int(s) for s in (vp != -1).all(dim=-1).sum(dim=-1).tolist()
                ]
            mm_inner["video"] = video_data
        multimodal_data = {"multimodal_data": mm_inner} if mm_inner else None
        return input_ids[0].to(torch.int32).tolist(), multimodal_data


# ---------------------------------------------------------------------------
# Gemma4ForConditionalGeneration (multimodal wrapper)
# ---------------------------------------------------------------------------


def _normalize_vision_patches(
    pixel_values: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    normalization: VisionNormalization,
) -> torch.Tensor:
    """Normalize raw uint8 RGB patches on their device, keeping padding patches at zero."""
    pixel_values = normalize_vision_pixels(pixel_values.reshape(-1, 3, 1), normalization).reshape(
        pixel_values.shape
    )
    if position_ids is not None:
        pixel_values.masked_fill_((position_ids == -1).all(dim=-1, keepdim=True), 0)
    return pixel_values


def _gemma4_square_grid(pixels: torch.Tensor) -> torch.Tensor:
    side = math.isqrt(pixels.shape[1])
    indices = torch.arange(side, device=pixels.device)
    grid = torch.stack(torch.meshgrid(indices, indices, indexing="xy"), dim=-1)
    return grid.reshape(1, -1, 2).expand(len(pixels), -1, -1)


def _gemma4_encode_view(param: MultimodalParams, modality: str) -> MultimodalParams:
    """Prepare the tower inputs for a full or selected request."""
    data = param.multimodal_data[modality]
    if modality == "audio":
        features = data["audio_features"]
        mask = data.get("audio_features_mask")
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if mask is not None and mask.ndim == 1:
            mask = mask.unsqueeze(0)
        payload = {"audio_features": features}
        if mask is not None:
            payload["audio_features_mask"] = mask
    else:
        pixels = data["pixel_values"]
        positions = data.get("image_position_ids")
        if (normalization := data.get("vision_normalization")) is not None:
            pixels = _normalize_vision_patches(pixels, positions, normalization)
        if positions is None and math.isqrt(pixels.shape[1]) ** 2 == pixels.shape[1]:
            positions = _gemma4_square_grid(pixels)
        seq_lens = data.get("image_seq_lens")
        if seq_lens is None:
            seq_lens = [pixels.shape[1]] * len(pixels)
        elif isinstance(seq_lens, torch.Tensor):
            seq_lens = seq_lens.tolist()
        elif isinstance(seq_lens, tuple):
            seq_lens = list(seq_lens)
        payload = {"pixel_values": pixels, "image_seq_lens": seq_lens}
        if positions is not None:
            payload["image_position_ids"] = positions

    partition = MultimodalItemPartition.batched()
    metadata = param.item_metadata
    if modality == "video" and metadata is not None:
        recorded = metadata.input_partitions.get("video", {}).get("pixel_values")
        if recorded is not None:
            partition = recorded
        elif (frame_counts := data.get("num_frames")) is not None:
            partition = MultimodalItemPartition.packed(frame_counts)
    refs, lengths = param.get_item_layout()
    layout = MultimodalItemMetadata(
        refs,
        encoder_token_lengths=metadata.encoder_token_lengths if metadata is not None else None,
        output_embedding_lengths=lengths,
        input_partitions={modality: {name: partition for name in payload}},
    )
    return MultimodalParams(
        multimodal_data={modality: payload, MULTIMODAL_ENCODER_ITEM_METADATA_KEY: layout}
    )


class Gemma4MultimodalModelBase(MultimodalModelMixin, PreTrainedModel):
    """Shared multimodal encoder flow for Gemma4 conditional generation models.

    Gemma4 declares its item-major ``pixel_values`` and ``audio_features``
    layouts, including their per-item position, length, and mask fields, through
    ``get_multimodal_item_partitions``, so the mixin's
    ``build_multimodal_encoder_input`` slices them without a Gemma4 override.
    """

    supported_encoder_attention_backends = {
        "vision": frozenset({"VANILLA", "TRTLLM", "FLASHINFER"}),
        "audio": frozenset(),  # Chunked local attention with relative-position bias.
    }

    supports_encoder_cache = True
    supports_multimodal_breakable_cuda_graph = True
    supports_mm_encoder_data_parallel = True
    uses_dynamic_encoder_groups = True
    supports_vision_gpu_normalize: ClassVar[bool] = True
    lora_owner = DecoderLoraOwner(module_path="language_model")

    @classmethod
    def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
        """Gemma4-specific defaults — see Gemma4ForCausalLM.get_model_defaults."""
        defaults = Gemma4ForCausalLM.get_model_defaults(llm_args)
        defaults.setdefault("kv_cache_config", {})["enable_swa_scratch_reuse"] = False
        return defaults

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> Literal["V2"]:
        """Prefer KV cache manager V2 — see Gemma4ForCausalLM."""
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(
        cls,
        pretrained_config: Any = None,
    ) -> Optional[Literal["CPP", "PYTHON"]]:
        """Prefer the Python transceiver so disaggregated serving over NIXL keeps V2.

        Multimodal disaggregated serving is currently rejected in __init__,
        but if it lands, the NIXL route must resolve to the Python
        transceiver for _resolve_kv_cache_manager_v2_auto to keep V2.
        """
        return "PYTHON"

    def _check_and_adjust_experts_implementation(self, *args, **kwargs):
        # transformers 5.x ``PreTrainedModel.__init__`` calls this with an
        # ``experts_implementation`` argument and fails for VL wrapper models
        # that do not directly contain MoE layers. TRT-LLM manages expert
        # implementations independently, so skip the check.
        return None

    @property
    def multimodal_data_device_paths(self) -> List[str]:
        """Dotted multimodal-data paths that the engine transfers to the GPU."""
        return [
            "image.pixel_values",
            "image.image_position_ids",
            "video.pixel_values",
            "video.image_position_ids",
            "audio.audio_features",
        ]

    def validate_multimodal_request_data(self, mm_data: dict) -> None:
        if mm_data.get("multimodal_embedding") is not None:
            return
        video = mm_data.get("video")
        if video is not None and video.get("num_frames") is None:
            raise ValueError("Gemma4 video inputs require num_frames from LLM.preprocess().")
        if any(mm_data.get(modality) is not None for modality in ("image", "video", "audio")):
            validate_multimodal_output_lengths(mm_data)

    # TODO(TRTLLM-14981): Implement finer-grained caching for videos.
    @classmethod
    def partition_encoder_cache(
        cls,
        param: MultimodalParams,
        encoder_cache: TensorLRUCache,
    ) -> Optional[EncoderCachePartition]:
        """Treat unsupported partial Gemma4 cache hits as full misses."""
        partition = super().partition_encoder_cache(param, encoder_cache)
        modality = cls._encoder_cache_modality(param)
        if (
            modality == "video"
            and partition is not None
            and not partition.is_full_hit
            and not partition.is_full_miss
        ):
            # Gemma4 flattens each video's frames into dim 0 before encoding, so the persistent
            # cache cannot (yet) rebuild a partial-hit input by video item. Re-encode the complete
            # video payload while retaining cache lookup and reuse for full hits.
            logger.warning_once(
                "Gemma4 video encoder cache has a partial hit, but frame slicing is not "
                "supported; re-encoding the complete video payload.",
                key="gemma4_video_encoder_cache_partial_hit_unsupported",
            )
            return EncoderCachePartition(
                hits={},
                miss_indices=list(range(len(partition.keys))),
                keys=partition.keys,
                looked_up=partition.looked_up,
            )
        if (
            modality in ("image", "audio")
            and partition is not None
            and not partition.is_full_hit
            and not partition.is_full_miss
        ):
            input_key = {"image": "pixel_values", "audio": "audio_features"}[modality]
            modality_data = param.multimodal_data[modality]
            input_tensor = modality_data.get(input_key) if isinstance(modality_data, dict) else None
            if (
                not isinstance(input_tensor, torch.Tensor)
                or input_tensor.dim() == 0
                or input_tensor.shape[0] != len(partition.keys)
            ):
                logger.warning_once(
                    f"Gemma4 {modality} encoder cache has a partial hit, but {input_key} is not "
                    "item-major; re-encoding the complete payload.",
                    key=f"gemma4_{modality}_encoder_cache_partial_hit_unsupported",
                )
                return EncoderCachePartition(
                    hits={},
                    miss_indices=list(range(len(partition.keys))),
                    keys=partition.keys,
                    looked_up=partition.looked_up,
                )
        return partition

    def get_multimodal_item_partitions(
        self,
        param: MultimodalParams,
        modality: str,
    ) -> dict[str, MultimodalItemPartition] | None:
        partitions = super().get_multimodal_item_partitions(param, modality)
        if partitions is not None:
            return partitions
        metadata = param.item_metadata
        if metadata is None:
            return None
        return _gemma4_input_partitions(param.multimodal_data, metadata).get(modality)

    def encode_multimodal_inputs(self, multimodal_params: List[MultimodalParams]) -> torch.Tensor:
        """Batch compatible requests by modality on the device selected by the executor."""
        views = []
        dtypes = {}
        fields = []
        groups = {}
        for param in multimodal_params:
            modalities = [
                modality
                for modality, field in (
                    ("image", "pixel_values"),
                    ("video", "pixel_values"),
                    ("audio", "audio_features"),
                )
                if param.multimodal_data.get(modality, {}).get(field) is not None
            ]
            if len(modalities) > 1:
                raise ValueError(
                    "Gemma4 requests containing multiple multimodal input types are not supported."
                )
            if not modalities:
                continue
            modality = modalities[0]
            if modality == "audio" and self.embed_audio is None:
                continue
            if modality not in groups:
                encoder = (
                    self._get_audio_features if modality == "audio" else self._get_image_features
                )
                groups[modality] = EncoderGroup((modality,), encoder)
            view = _gemma4_encode_view(param, modality)
            views.append(view)
            if modality == "audio":
                continue
            payload = view.multimodal_data[modality]
            for name, value in payload.items():
                if isinstance(value, torch.Tensor):
                    key = (modality, name, value.device, value.shape[1:])
                    dtypes[key] = torch.promote_types(dtypes.get(key, value.dtype), value.dtype)
                    fields.append((payload, name, key))
        if not views:
            raise ValueError("Gemma4 received active multimodal parameters without encoder inputs")
        # Match torch.cat's dtype promotion for equal shapes after raw pixel normalization.
        for payload, name, key in fields:
            if payload[name].dtype != dtypes[key]:
                payload[name] = payload[name].to(dtypes[key])
        return encode_multimodal_by_groups(tuple(groups.values()), views, self)

    @staticmethod
    def get_sub_model_config(
        model_config: ModelConfig[Gemma4Config],
        name: str,
    ) -> ModelConfig:
        assert name in ["text_config", "vision_config", "audio_config"], (
            f"Expected subconfig name to be 'text_config', 'vision_config', "
            f"or 'audio_config'. Got {name} instead."
        )
        pretrained_config = getattr(model_config.pretrained_config, name)
        quant_config = model_config.quant_config if name == "text_config" else None
        attn_backend = (
            model_config.attn_backend
            if name == "text_config"
            else model_config.get_encoder_attention_backend(name.removesuffix("_config"), "TRTLLM")
        )
        sub_config: ModelConfig = dataclasses.replace(
            model_config,
            pretrained_config=pretrained_config,
            attn_backend=attn_backend,
            quant_config=quant_config,
        )
        # extra_attrs is init=False and would otherwise be reset by replace().
        # All submodels execute under the top-level engine registry.
        sub_config.extra_attrs = model_config.extra_attrs
        if (
            hasattr(sub_config.pretrained_config, "torch_dtype")
            and sub_config.pretrained_config.torch_dtype is None
        ):
            sub_config.pretrained_config.torch_dtype = model_config.pretrained_config.torch_dtype
        return sub_config

    def post_config(self):
        self.config = self.llm.config
        self.model_config.pretrained_config = self.llm.config
        layer_specs = self.llm.model_config.kv_cache_layer_specs
        if layer_specs is not None:
            self.model_config.set_kv_cache_layer_specs(layer_specs)

    @property
    def draft_config(self):
        return self.llm.draft_config

    @property
    def draft_model(self):
        return self.llm.draft_model

    def load_draft_weights(self, weights, weight_mapper=None):
        self.llm.load_draft_weights(weights, weight_mapper)

    def prepare_breakable_cuda_graph_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        prepared_inputs = super().prepare_breakable_cuda_graph_inputs(inputs)
        if (
            self.llm.model.hidden_size_per_layer_input
            and prepared_inputs.get("ple_input_ids") is None
        ):
            prepared_inputs["ple_input_ids"] = inputs.get("input_ids")
        return prepared_inputs

    def get_language_model_extra_forward_kwargs(
        self,
        *,
        attn_metadata: Any,
        raw_input_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        mm_inputs: PreparedLlmInputs,
        lora_params=None,
        spec_metadata=None,
        resource_manager=None,
        **forward_kwargs,
    ) -> Dict:
        """Build Gemma4-specific language-model forward arguments.

        Generation-only batches need no multimodal token-type ids for context masking.
        """
        mm_token_type_ids = None
        if (
            attn_metadata.num_contexts > 0
            and raw_input_ids is not None
            and mm_inputs.input_ids is None
        ):
            mm_token_type_ids = torch.zeros_like(raw_input_ids, dtype=torch.long)
            mm_token_type_ids[raw_input_ids == self.image_token_ids[0]] = 1
            if self.video_token_ids is not None:
                mm_token_type_ids[raw_input_ids == self.video_token_ids[0]] = 2
            if self.audio_token_ids is not None:
                mm_token_type_ids[raw_input_ids == self.audio_token_ids[0]] = 3

        ple_input_ids = None
        if mm_token_type_ids is not None and self.llm.model.hidden_size_per_layer_input:
            text_config = getattr(self.config, "text_config", self.config)
            pad_id = getattr(text_config, "pad_token_id", None)
            if pad_id is not None:
                ple_input_ids = torch.where(
                    mm_token_type_ids > 0,
                    torch.full_like(raw_input_ids, pad_id),
                    raw_input_ids,
                )
        return {
            "mm_token_type_ids": mm_token_type_ids,
            "ple_input_ids": ple_input_ids,
            "lora_params": lora_params,
            "spec_metadata": spec_metadata,
            "resource_manager": resource_manager,
            "orig_input_ids": raw_input_ids,
        }

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        return self._mm_token_ids

    @property
    def embedding_dim(self) -> int:
        return self.text_embedding_layer.embedding_dim

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.text_embedding_layer.weight.dtype


@register_auto_model("Gemma4ForConditionalGeneration")
@register_input_processor(
    Gemma4InputProcessor,
    model_type="gemma4",
    # Gemma4's HF chat template is ContentFormat.OPENAI: it iterates the
    # content list-of-dicts in order and emits ``<|image|>`` / ``<|audio|>``
    # tokens at exactly the position where each media item appears.  That
    # makes the *order* of items in the OpenAI content list load-bearing.
    #
    # ``interleave_placeholders=True`` opts this model into the
    # position-preserving build path in ``MultimodalLmEvalWrapper`` and
    # ``serve/chat_utils.py`` — when the user prompt embeds placeholders
    # inside text (e.g. MMMU Pro: "Consider <image 1>. What does <image 2>
    # show?"), the corresponding ``content_parts`` entry sits at the same
    # position, preserving question grounding.  ``placeholder_placement``
    # is retained as a fallback for callers that still bulk-insert (e.g.
    # ``add_multimodal_placeholders`` against a pre-stripped string).
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={
            "image": "<|image|>",
            "audio": "<|audio|>",
            "video": "<|video|>",
        },
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.OPENAI,
        interleave_placeholders=True,
    ),
)
class Gemma4ForConditionalGeneration(Gemma4MultimodalModelBase):
    """Gemma4 multimodal model: LLM + vision tower + multimodal embedder.

    Follows the Gemma3VLM pattern but adapted for Gemma4's architecture:
    - Custom vision tower with 2D RoPE and spatial pooling
    - Multimodal embedder with pre-projection RMSNorm (no scale)
    - Support for image_position_ids (2D patch coordinates)
    - mm_token_type_ids-based bidirectional masking
    """

    # fmt: off
    supported_encoder_attention_backends = Gemma4MultimodalModelBase.supported_encoder_attention_backends
    # fmt: on

    build_mtp_draft_model_from_config = True
    supports_mm_encoder_item_scheduling = True

    def __init__(self, model_config: ModelConfig[Gemma4Config]):
        if _is_mm_disagg():
            raise NotImplementedError(
                "Gemma4ForConditionalGeneration does not support "
                "disaggregated inference yet. Please unset the "
                f"{_MULTIMODAL_ENV_NAME} environment variable, "
                "or set it to '0'."
            )

        config = model_config.pretrained_config
        super().__init__(config)

        # Pin multimodal tensors to the local rank so each rank of a multi-GPU
        # run operates on its own device (avoids silent cross-rank copies or
        # multi-node crashes).  model_config.mapping is always populated; fall
        # back to cuda:0 only for the unit-test path that never goes through
        # Mapping.
        _local_rank = getattr(getattr(model_config, "mapping", None), "local_rank", 0) or 0
        self._device = f"cuda:{_local_rank}"
        self.model_dtype = getattr(config, "torch_dtype", torch.bfloat16)
        self._top_config = config  # Preserve before post_config replaces it

        self.image_token_ids = torch.tensor(
            [config.image_token_id], dtype=torch.int32, device=self._device
        )
        self.audio_token_ids = (
            torch.tensor([config.audio_token_id], dtype=torch.int32, device=self._device)
            if getattr(config, "audio_token_id", None) is not None
            else None
        )
        self.video_token_ids = (
            torch.tensor([config.video_token_id], dtype=torch.int32, device=self._device)
            if getattr(config, "video_token_id", None) is not None
            else None
        )

        _mm_ids = [config.image_token_id]
        if getattr(config, "audio_token_id", None) is not None:
            _mm_ids.append(config.audio_token_id)
        if getattr(config, "video_token_id", None) is not None:
            _mm_ids.append(config.video_token_id)
        self._mm_token_ids = torch.tensor(_mm_ids, dtype=torch.int32)

        model_config_cp = model_config.deepcopy_with_shared_extra_attrs()
        self.model_config = model_config_cp
        encoder_model_config = (
            make_multimodal_encoder_model_config(model_config_cp)
            if config.vision_config is not None or config.audio_config is not None
            else model_config_cp
        )

        # --- Language model ---
        # Remap quantization exclude_modules patterns from HF naming to
        # TRT-LLM naming so that excluded layers (e.g., attention for
        # NVFP4) are correctly identified by apply_quant_config_exclude_modules
        # inside the LLM sub-model.
        # HF: "model.language_model.layers.X.self_attn*"
        # TRT-LLM CausalLM sub-model: "model.layers.X.self_attn*"
        qc = getattr(model_config_cp, "quant_config", None)
        if qc and getattr(qc, "exclude_modules", None):
            remapped = []
            for pat in qc.exclude_modules:
                remapped.append(pat)
                if pat.startswith("model.language_model."):
                    remapped.append(pat.replace("model.language_model.", "model."))
            qc.exclude_modules = remapped
        llm_model_config = self.get_sub_model_config(model_config_cp, "text_config")
        self.llm = Gemma4ForCausalLM(llm_model_config)

        # --- Vision tower (native TRT-LLM, see modeling_gemma4_vision.py) ---
        if config.vision_config is not None:
            vision_model_config = self.get_sub_model_config(encoder_model_config, "vision_config")
            self.vision_tower = Gemma4VisionModel(vision_model_config).eval().to(self._device)
            vision_config: Gemma4VisionConfig = config.vision_config
            vision_hidden = vision_config.hidden_size
            text_hidden = config.text_config.hidden_size
            vision_eps = vision_config.rms_norm_eps
            self.embed_vision = (
                Gemma4MultimodalEmbedder(
                    mm_hidden_size=vision_hidden,
                    text_hidden_size=text_hidden,
                    eps=vision_eps,
                    dtype=self.model_dtype,
                    mapping=encoder_model_config.mapping,
                )
                .eval()
                .to(self._device)
            )
        else:
            self.vision_tower = None
            self.embed_vision = None

        # --- Audio tower (native TRT-LLM, see modeling_gemma4_audio.py) ---
        if config.audio_config is not None:
            audio_model_config = self.get_sub_model_config(encoder_model_config, "audio_config")
            self.audio_tower = Gemma4AudioModel(audio_model_config).eval().to(self._device)
            audio_config: Gemma4AudioConfig = config.audio_config
            audio_hidden = getattr(audio_config, "output_proj_dims", audio_config.hidden_size)
            text_hidden = config.text_config.hidden_size
            audio_eps = audio_config.rms_norm_eps
            self.embed_audio = (
                Gemma4MultimodalEmbedder(
                    mm_hidden_size=audio_hidden,
                    text_hidden_size=text_hidden,
                    eps=audio_eps,
                    dtype=self.model_dtype,
                    mapping=encoder_model_config.mapping,
                )
                .eval()
                .to(self._device)
            )
        else:
            self.audio_tower = None
            self.embed_audio = None

        self.post_config()
        self.is_loaded = True

    def load_weights(self, weights: Dict, weight_mapper: BaseWeightMapper):
        # Gemma4 checkpoint keys: model.language_model.X -> need model.X for LLM
        # Remap: "model.language_model.layers.0..." -> "model.layers.0..."
        _LANG = "model.language_model."
        llm_weights = {}
        for k, v in weights.items():
            if k.startswith(_LANG):
                llm_weights["model." + k[len(_LANG) :]] = v
        self.llm.load_weights(llm_weights, weight_mapper)

        # Strip outer "model." for non-LLM components
        stripped = {
            (k[len("model.") :] if k.startswith("model.") else k): v for k, v in weights.items()
        }

        if self.vision_tower is not None:
            vit_weights = filter_weights("vision_tower", stripped)
            self.vision_tower.load_weights(vit_weights)

        if self.embed_vision is not None:
            embed_v_weights = filter_weights("embed_vision", stripped)
            self.embed_vision.load_weights(embed_v_weights)

        if self.audio_tower is not None:
            audio_weights = filter_weights("audio_tower", stripped)
            self.audio_tower.load_weights(audio_weights)

        if self.embed_audio is not None:
            embed_a_weights = filter_weights("embed_audio", stripped)
            self.embed_audio.load_weights(embed_a_weights)

    @nvtx_range("[Vision] process")
    def _get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_position_ids: Optional[torch.Tensor] = None,
        image_seq_lens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        # Single batched vision-tower call across all images in this LLM step.
        # ``Gemma4VisionModel.forward`` flattens valid patches across the
        # batch and runs FULL attention with per-image ``cu_seqlens`` via
        # varlen ``attn_metadata`` (same pattern as Qwen2VL / LlavaNext).
        # ``pixel_values`` arrives shape ``(B, max_patches, 3*patch_size**2)``
        # already cross-request ``torch.cat``-ed in ``forward``, so all
        # images share ``max_patches`` (image processor pads with -1
        # sentinels in ``image_position_ids`` for variable image sizes).
        pooling_k2 = self._top_config.vision_config.pooling_kernel_size**2
        target_dtype = self.embed_vision.embedding_projection.weight.dtype

        max_patches = pixel_values.shape[1]

        if image_position_ids is None:
            # Square images with implicit row-major grid coordinates.
            image_position_ids = _gemma4_square_grid(pixel_values)

        output_length = max_patches // pooling_k2

        with torch.autocast(device_type="cuda", dtype=self.model_dtype):
            output = self.vision_tower(
                pixel_values,
                image_position_ids,
                output_length=output_length,
                image_seq_lens=image_seq_lens,
            )
            # ``last_hidden_state`` is flat ``(N_valid_pool_tokens_total, hidden_size)``
            # after pooler+strip; ``embed_vision`` is token-wise (RMSNorm +
            # Linear), so shape doesn't matter for projection.
            projected = self.embed_vision(output.last_hidden_state.to(target_dtype))

        return projected.contiguous()

    @nvtx_range("[Audio] process")
    def _get_audio_features(
        self,
        audio_features: torch.Tensor,
        audio_features_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Process audio features through audio tower and embedder.

        Returns a 2-D tensor of shape (total_audio_tokens, text_hidden) so
        that it can be concatenated with image features before being fused
        into the LLM input embeddings.
        """
        num_audio_tokens = None
        if (
            audio_features_mask is not None
            and audio_features_mask.device.type == "cpu"
            and audio_features_mask.dtype == torch.bool
        ):
            # The audio tower samples the mask through two stride-2 stages.
            # Read its output size before H2D, avoiding CUDA nonzero's host sync.
            num_audio_tokens = int(audio_features_mask[:, ::4].sum().item())
        target_dtype = self.embed_audio.embedding_projection.weight.dtype
        with torch.autocast(device_type="cuda", dtype=self.model_dtype):
            if audio_features_mask is not None:
                output = self.audio_tower(
                    audio_features,
                    attention_mask=audio_features_mask.to(audio_features.device, non_blocking=True),
                )
            else:
                output = self.audio_tower(audio_features)
            hidden = output.last_hidden_state  # (B, T, H_audio)
            projected = self.embed_audio(hidden.to(target_dtype))  # (B, T, H_text)
        # Optionally drop padding frames reported by the audio tower.
        tower_mask = getattr(output, "attention_mask", None)
        if (
            tower_mask is not None
            and tower_mask.dtype == torch.bool
            and audio_features_mask is not None
        ):
            if num_audio_tokens is None:
                # Direct callers may already have placed the mask on CUDA.
                projected = projected[tower_mask]
            else:
                indices = torch.nonzero_static(
                    tower_mask.reshape(-1), size=num_audio_tokens
                ).flatten()
                projected = projected.reshape(-1, projected.shape[-1]).index_select(0, indices)
        else:
            projected = projected.reshape(-1, projected.shape[-1])
        return projected.contiguous()
