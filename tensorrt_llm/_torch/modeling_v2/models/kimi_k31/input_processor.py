# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1's input processor: turns an image prompt into token ids and the packed MoonViT inputs.

``routing.input_processor_class`` returns :class:`K31InputProcessor` and registers the prompt placeholders of
:data:`KIMI_K31_PLACEHOLDER_METADATA` for model_type ``kimi_k31``. The driver process builds the processor without
building the model, so this module imports no target. :class:`K31InputProcessor` runs the checkpoint's HF
``AutoProcessor`` (Moon-Patch tiling of each image), expands each media placeholder to one token per output embedding,
and describes each image's patches and output embeddings. Image prefill requires a local vision tower.
Disaggregated generation uses the KV from the context server. Each target's ``K31VisionTower`` reads
``pixel_values`` and ``image_grid_thw`` from ``multimodal_data["image"]``. The largest grid the processor
produces is given by :func:`moonvit_max_image_grid`.

A prompt without images is tokenized by :class:`KimiPromptEncoder`: a Kimi checkpoint ships a tiktoken tokenizer
(``TikTokenTokenizer`` in its ``tokenization_kimi.py``), and Hugging Face's generic slow path splits the added tokens
out of the text character by character in Python and maps every BPE token through string lookups. The encoder splits
the text on the added tokens with one regex and encodes the text between them with the tokenizer's native tiktoken
``encode``, which gives the same ids several times faster. A tokenizer or an option whose split a regex cannot
reproduce exactly takes Hugging Face's path.
"""

from __future__ import annotations

import array
import functools
import json
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

from tensorrt_llm._torch.models.kimi_k3_processor_utils import KimiK3TokenIdExpansionMixin
from tensorrt_llm._torch.models.kimi_k3_processor_utils import as_pil_image as _as_pil_image
from tensorrt_llm.inputs import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    TextPrompt,
)
from tensorrt_llm.inputs.multimodal import (
    MultimodalItemMetadata,
    _call_hf_processor,
    _token_id_array,
    _tokenize_text,
)
from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
from tensorrt_llm.sampling_params import SamplingParams

#: The media placeholder token (``<|media_pad|>``) when the config names none; an in-vocabulary id.
MEDIA_PLACEHOLDER_TOKEN_ID = 163605
#: The text vocabulary size when the text config names none.
_VOCAB_SIZE = 163840

# Processor limits used when the HF image processor has no ``media_proc_cfg``.
_DEFAULT_IN_PATCH_LIMIT = 16384
_DEFAULT_PATCH_LIMIT_ON_ONE_SIDE = 512


# ---------------------------------------------------------------------------
# Processor geometry
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _navit_max_patches(
    patch_size: int, merge_size: int, in_patch_limit: int, patch_limit_on_one_side: int
) -> int:
    """Return the most patches the HF ``navit_resize_image`` produces for any image size.

    The processor scales ``(w, h)`` by ``min(1, sqrt(in_patch_limit / (w // p * h // p)),
    side / w, side / h)``, where ``p`` is the patch size and ``side`` is
    ``patch_limit_on_one_side * p`` pixels, then pads each side up to a multiple of
    ``merge_size * p``. Flooring ``w // p`` and the padding let a grid exceed
    ``in_patch_limit``. All images with ``w // p == a`` and ``h // p == b`` (``a = 1`` also
    covers ``w < p``) resize to at most the cell's largest width and height under the largest
    scale any of them gets, so the largest cell bound bounds every image. The cells cover
    sides up to ``4 * patch_limit_on_one_side`` patches; the side limit scales a larger image
    down by more than 4x on that side.
    """
    factor = merge_size * patch_size
    side_px = patch_limit_on_one_side * patch_size
    cells = np.arange(1, 4 * patch_limit_on_one_side + 1, dtype=np.int64)
    largest_px = patch_size * cells + patch_size - 1
    smallest_px = np.where(cells > 1, patch_size * cells, 1)

    def padded_side(px: np.ndarray, scale: np.ndarray) -> np.ndarray:
        resized = np.clip(np.floor(px * scale).astype(np.int64), 1, side_px)
        return merge_size * -(-resized // factor)

    best = 0
    # The bound is symmetric in width and height, so cells with b >= a suffice.
    for index, a in enumerate(cells.tolist()):
        scale = np.minimum(
            np.minimum(1.0, np.sqrt(in_patch_limit / (a * cells[index:]))),
            np.minimum(side_px / smallest_px[index], side_px / smallest_px[index:]),
        )
        patches = padded_side(largest_px[index], scale) * padded_side(largest_px[index:], scale)
        best = max(best, int(patches.max()))
    return best


class _MoonViTGeometry(NamedTuple):
    """HF processor limits that bound MoonViT grids; all but ``patch_size`` are in patches."""

    # Pixels per patch side.
    patch_size: int
    # Padding unit of ``navit_resize_image``.
    resize_merge_size: int
    # Spatial kernel ``(kh, kw)`` of the encoder's patch merger.
    merge_kernel_size: Tuple[int, int]
    in_patch_limit: int
    patch_limit_on_one_side: int


def _moonvit_geometry(
    media_proc_cfg: Dict[str, Any],
    merge_kernel_size: Tuple[int, int],
    vision_patch_size: Optional[int],
) -> _MoonViTGeometry:
    """The grid limits of an HF image processor ``media_proc_cfg`` and the encoder's merge kernel."""
    cfg = media_proc_cfg
    return _MoonViTGeometry(
        patch_size=int(cfg.get("patch_size") or vision_patch_size or 14),
        resize_merge_size=int(cfg.get("merge_kernel_size") or merge_kernel_size[0]),
        merge_kernel_size=merge_kernel_size,
        in_patch_limit=int(cfg.get("in_patch_limit") or _DEFAULT_IN_PATCH_LIMIT),
        patch_limit_on_one_side=int(
            cfg.get("patch_limit_on_one_side") or _DEFAULT_PATCH_LIMIT_ON_ONE_SIDE
        ),
    )


def _max_image_patches(geometry: _MoonViTGeometry) -> int:
    """The most patches one processed image can have."""
    return _navit_max_patches(
        geometry.patch_size,
        geometry.resize_merge_size,
        geometry.in_patch_limit,
        geometry.patch_limit_on_one_side,
    )


def _largest_grid(geometry: _MoonViTGeometry, max_patches: int) -> Optional[Tuple[int, int]]:
    """Return the legal ``(h, w)`` with the most patches, at most ``max_patches``.

    Sides are multiples of the merge kernel and at most ``patch_limit_on_one_side``. Among
    the grids with the most patches, the most square one is returned.
    """
    kernel_h, kernel_w = geometry.merge_kernel_size
    side_limit = geometry.patch_limit_on_one_side
    best: Optional[Tuple[int, int]] = None
    for height in range(kernel_h, side_limit + 1, kernel_h):
        width = min(side_limit, max_patches // height) // kernel_w * kernel_w
        if width < kernel_w:
            break
        if best is None or (height * width, -abs(height - width)) > (
            best[0] * best[1],
            -abs(best[0] - best[1]),
        ):
            best = (height, width)
    return best


def moonvit_max_image_grid(
    media_proc_cfg: Dict[str, Any],
    merge_kernel_size: Tuple[int, int],
    vision_patch_size: Optional[int],
) -> Optional[Tuple[int, int, int]]:
    """The ``(t, h, w)`` grid of the largest image the HF processor of ``media_proc_cfg`` produces: the image
    largest legal grid within the processor's patch bound (sides multiples of the merge kernel, at most
    ``patch_limit_on_one_side``). None when no grid fits."""
    geometry = _moonvit_geometry(media_proc_cfg, merge_kernel_size, vision_patch_size)
    grid = _largest_grid(geometry, _max_image_patches(geometry))
    return None if grid is None else (1, *grid)


# ---------------------------------------------------------------------------
# Input processor
# ---------------------------------------------------------------------------


class K31InputProcessor(
    KimiK3TokenIdExpansionMixin, BaseMultimodalInputProcessor, BaseMultimodalDummyInputsBuilder
):
    """The Kimi K3 / K3.1 image input processor.

    The checkpoint's ``AutoProcessor`` (``KimiK3Processor``, loaded via ``trust_remote_code``) tiles each image and
    returns ``grid_thws`` / ``pixel_values``. The framework injects the ``<|kimi_image_placeholder|>`` marker (see
    :data:`KIMI_K31_PLACEHOLDER_METADATA`), which ``KimiK3Processor.update_raw_text`` expands into a ``<|media_pad|>``
    (id 163605); ``call_with_text_prompt`` repeats it to ``(h // merge_kh) * (w // merge_kw)`` tokens per image.
    Pre-tokenized prompts may use either canonical single-token ``<|media_pad|>`` placeholders or tokenized
    ``<|kimi_image_placeholder|>`` sequences via ``call_with_token_ids``.

    Args:
        model_path: Path to the HF model directory.
        config: HuggingFace pretrained config.
        tokenizer: Tokenizer instance.
        trust_remote_code: Whether to allow custom code from the model repo.
    """

    _kimi_model_name: ClassVar[str] = "Kimi K3.1"

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: PreTrainedTokenizerBase,
        trust_remote_code: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            model_path=model_path,
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
        self._config = config
        self._tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=trust_remote_code,
                use_fast=self.use_fast,
            )
        )
        self._encode_prompt = KimiPromptEncoder(self._tokenizer)
        self._processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=self.use_fast,
        )
        self._model_path = model_path

        text_config = getattr(config, "text_config", config)
        self._dtype = getattr(text_config, "torch_dtype", torch.bfloat16)
        if isinstance(self._dtype, str):
            self._dtype = getattr(torch, self._dtype, torch.bfloat16)

        self._media_placeholder_token_id = getattr(
            config, "media_placeholder_token_id", MEDIA_PLACEHOLDER_TOKEN_ID
        )

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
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

    def get_vocab_size(self) -> int:
        """Return the text vocabulary size."""
        text_config = getattr(self._config, "text_config", self._config)
        return getattr(text_config, "vocab_size", _VOCAB_SIZE)

    def get_mm_token_ids(self) -> Optional[torch.Tensor]:
        """Return the media placeholder token id.

        ``call_with_text_prompt`` expands each ``<|media_pad|>`` into one copy of this in-vocabulary id per output
        embedding, so the executor locates the image positions with ``torch.isin(input_ids, mm_token_ids)``.
        """
        return torch.tensor([self._media_placeholder_token_id], dtype=torch.int32)

    def get_num_tokens_per_image(self, *, image: Union[Image.Image, torch.Tensor], **kwargs) -> int:
        """Calculate the number of tokens for a single image.

        Delegates to the HF image processor's ``media_tokens_calculator``, which accounts for
        Moon-Patch dynamic tiling, the spatial merge kernel and the patch size.

        Args:
            image: PIL image or Torch tensor to compute the token count for.

        Returns:
            Number of visual tokens this image produces after
            MoonViT3d + PatchMergerMLP.
        """
        image = _as_pil_image(image)
        image_processor = getattr(self._processor, "image_processor", None)
        if image_processor is not None and hasattr(image_processor, "media_tokens_calculator"):
            media_input = {"type": "image", "image": image}
            return image_processor.media_tokens_calculator(media_input)

        # Fallback: compute from the processor geometry using the same
        # formula as navit_resize_image in the HF reference code.
        geometry = self._moonvit_geometry()
        patch_size = geometry.patch_size
        merge_k = geometry.resize_merge_size

        w, h = image.size
        factor = merge_k * patch_size
        in_patch_limit = geometry.in_patch_limit
        patch_limit_on_one_side = geometry.patch_limit_on_one_side
        s1 = math.sqrt(in_patch_limit / (max(1.0, w // patch_size) * max(1.0, h // patch_size)))
        s2 = patch_limit_on_one_side * patch_size / w
        s3 = patch_limit_on_one_side * patch_size / h
        scale = min(1.0, s1, s2, s3)
        new_w = min(max(1, int(w * scale)), patch_limit_on_one_side * patch_size)
        new_h = min(max(1, int(h * scale)), patch_limit_on_one_side * patch_size)
        pad_w = (factor - new_w % factor) % factor
        pad_h = (factor - new_h % factor) % factor
        token_w = (new_w + pad_w) // factor
        token_h = (new_h + pad_h) // factor
        return token_h * token_w

    def _merge_kernel_size(self) -> Tuple[int, int]:
        """Return the encoder patch-merger kernel ``(kh, kw)`` from the vision config."""
        vision_cfg = getattr(self._config, "vision_config", self._config)
        if isinstance(vision_cfg, dict):
            merge_kernel_size = vision_cfg.get("merge_kernel_size")
        else:
            merge_kernel_size = getattr(vision_cfg, "merge_kernel_size", None)
        if merge_kernel_size is None:
            return 2, 2
        if isinstance(merge_kernel_size, int):
            return merge_kernel_size, merge_kernel_size
        kernel_h, kernel_w = merge_kernel_size
        return int(kernel_h), int(kernel_w)

    def _moonvit_geometry(self) -> _MoonViTGeometry:
        """Read the grid limits from the loaded HF image processor's ``media_proc_cfg``."""
        image_processor = getattr(self._processor, "image_processor", None)
        vision_cfg = getattr(self._config, "vision_config", self._config)
        vision_patch_size = (
            vision_cfg.get("patch_size")
            if isinstance(vision_cfg, dict)
            else getattr(vision_cfg, "patch_size", None)
        )
        return _moonvit_geometry(
            getattr(image_processor, "media_proc_cfg", None) or {},
            self._merge_kernel_size(),
            vision_patch_size,
        )

    def _media_item_lengths(self, image_data: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        """Return the encoder patches and output embeddings of every packed image.

        Raises:
            ValueError: If a grid is outside the processor geometry or the pixel payload does not hold exactly the
                patches of its grids.
        """
        geometry = self._moonvit_geometry()
        kernel_h, kernel_w = geometry.merge_kernel_size
        side_limit = geometry.patch_limit_on_one_side
        max_patches = _max_image_patches(geometry)
        grid_rows = [
            tuple(int(value) for value in row)
            for row in torch.as_tensor(image_data["image_grid_thw"]).tolist()
        ]
        encoder_lengths: List[int] = []
        output_lengths: List[int] = []
        for t, h, w in grid_rows:
            if (
                t != 1
                or not (1 <= h <= side_limit and 1 <= w <= side_limit)
                or h % kernel_h
                or w % kernel_w
                or h * w > max_patches
            ):
                raise ValueError(
                    f"Processed Kimi image grid (t={t}, h={h}, w={w}) is outside the processor geometry: "
                    f"t = 1, sides <= {side_limit} and divisible by {geometry.merge_kernel_size}, and at "
                    f"most {max_patches} patches"
                )
            encoder_lengths.append(h * w)
            output_lengths.append((h // kernel_h) * (w // kernel_w))
        pixel_values = image_data.get("pixel_values")
        if isinstance(pixel_values, torch.Tensor) and pixel_values.shape[0] != sum(encoder_lengths):
            raise ValueError(
                f"pixel_values holds {pixel_values.shape[0]} patches, but its grids have "
                f"{sum(encoder_lengths)}"
            )
        return encoder_lengths, output_lengths

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        """Return one encoder item per image, in prompt order.

        An item costs its pre-merge patches and yields one embedding per merged cell of its grid.
        """
        prepared = super().get_mm_item_metadata(prompt_token_ids, multimodal_data, mm_item_order)
        image_data = multimodal_data.get("image")
        if (
            multimodal_data.get("multimodal_embedding") is not None
            or not isinstance(image_data, dict)
            or image_data.get("image_grid_thw") is None
        ):
            return prepared
        encoder_lengths, output_lengths = self._media_item_lengths(image_data)
        if mm_item_order:
            item_refs = [(entry["modality"], entry["index"]) for entry in mm_item_order]
        elif prepared is not None:
            item_refs = list(prepared.item_refs)
        else:
            item_refs = [("image", index) for index in range(len(encoder_lengths))]
        if len(item_refs) != len(encoder_lengths) or any(
            modality != "image" or not 0 <= index < len(encoder_lengths)
            for modality, index in item_refs
        ):
            raise ValueError(
                f"Prompt multimodal items {item_refs} do not match the {len(encoder_lengths)} processed Kimi images"
            )
        return MultimodalItemMetadata(
            item_refs,
            encoder_token_lengths=[encoder_lengths[index] for _, index in item_refs],
            output_embedding_lengths=[output_lengths[index] for _, index in item_refs],
        )

    @torch.inference_mode()
    def call_with_text_prompt(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Tokenize the prompt and run the HF processor over its images.

        The HF ``AutoProcessor`` applies Moon-Patch dynamic tiling to each image, builds its ``pixel_values`` and
        tokenizes the text with one media placeholder per image, which is then repeated to the image's output
        embeddings. A prompt without images is tokenized by :class:`KimiPromptEncoder`.

        Args:
            inputs: Text prompt with optional ``multi_modal_data`` (images only).
            sampling_params: Sampling configuration.

        Returns:
            ``(token_ids, extra_processed_inputs)``; with images, ``extra_processed_inputs["multimodal_data"]["image"]``
            holds ``pixel_values`` and ``image_grid_thw``.

        Raises:
            ValueError: For a modality other than images.
        """
        text_prompt = inputs.get("prompt")
        mm_data = inputs.get("multi_modal_data", {}) or {}
        unsupported = sorted(
            modality for modality, items in mm_data.items() if modality != "image" and items
        )
        if unsupported:
            raise ValueError(f"Kimi K3.1 takes image inputs only, got {unsupported}")
        images = mm_data.get("image", [])

        if not images:
            ids = self._encode_prompt(text_prompt)
            if sampling_params is not None and sampling_params.truncate_prompt_tokens is not None:
                ids = ids[-sampling_params.truncate_prompt_tokens :]
            if self._media_placeholder_token_id in ids:
                raise ValueError("Kimi media placeholder requires a corresponding image")
            return ids, {}

        # The HF processor takes either chat ``messages`` or ``medias`` and the formatted ``text``; the prompt is
        # already formatted. The serving layer may pass images as tensors (format "pt"), the HF processor takes PIL.
        medias: List[Dict[str, Any]] = [
            {"type": "image", "image": _as_pil_image(img)} for img in images
        ]
        processed = _call_hf_processor(
            self._processor, dict(medias=medias, text=text_prompt, return_tensors="pt")
        )
        input_ids = processed["input_ids"][0]

        # Repeat each <|media_pad|> to the number of rows the vision tower produces for its image,
        # (h // merge_kh) * (w // merge_kw) for its grid (t, h, w). The repeated id stays the in-vocabulary
        # placeholder, so the executor finds the image positions with the model's ``multimodal_token_ids``.
        placeholder_id = self._media_placeholder_token_id
        grid_thws = processed.get("grid_thws", processed.get("image_grid_thw"))
        if grid_thws is None or len(grid_thws) != len(images):
            raise ValueError("Kimi image processor must return one grid per input image")
        merge_kh, merge_kw = self._merge_kernel_size()
        tokens_per_media = [(h // merge_kh) * (w // merge_kw) for _, h, w in grid_thws.tolist()]
        new_ids: List[int] = []
        media_idx = 0
        for tok in input_ids.tolist():
            if tok == placeholder_id:
                if media_idx >= len(tokens_per_media):
                    raise ValueError(
                        f"More media placeholder tokens ({media_idx + 1}) in input_ids than images in "
                        f"grid_thws ({len(tokens_per_media)}). Check that the prompt has the correct number "
                        f"of <|media_pad|> tokens."
                    )
                new_ids.extend([placeholder_id] * tokens_per_media[media_idx])
                media_idx += 1
            else:
                new_ids.append(tok)
        if media_idx != len(images):
            raise ValueError(f"Found {media_idx} media placeholders for {len(images)} input images")
        input_ids = torch.tensor(_token_id_array(new_ids, dtype=np.int32), dtype=torch.int32)

        multimodal_data: Dict[str, Any] = {}
        pixel_values = processed.get("pixel_values")
        if pixel_values is not None:
            image_entry: Dict[str, Any] = {"pixel_values": pixel_values}
            image_entry["image_grid_thw"] = grid_thws
            multimodal_data["image"] = image_entry

        return input_ids.to(torch.int32).tolist(), {
            "multimodal_data": multimodal_data,
        }


# Prompt placeholders of the Kimi K3 / K3.1 vision input (registered for ``kimi_k31`` by
# ``routing.input_processor_class``).
KIMI_K31_PLACEHOLDER_METADATA = MultimodalPlaceholderMetadata(
    placeholder_map={
        "image": "<|kimi_image_placeholder|>",
    },
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
    # K3's reference renderer concatenates content parts with no separator.
    placeholders_separator="",
)


# Prompt tokenization


def is_kimi_tiktoken_tokenizer(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` is the ``TikTokenTokenizer`` of a Kimi checkpoint's ``tokenization_kimi.py``."""
    tokenizer_type = type(tokenizer)
    return tokenizer_type.__name__ == "TikTokenTokenizer" and tokenizer_type.__module__.endswith(
        ".tokenization_kimi"
    )


def build_added_token_pattern(tokenizer: Any, added: Dict[str, int]) -> Optional[re.Pattern]:
    """The regex that splits text on added tokens the way Hugging Face does.

    Args:
        tokenizer: The Hugging Face tokenizer.
        added: Its added vocabulary, ``tokenizer.get_added_vocab()``.

    Returns:
        A pattern whose ``split`` keeps the added tokens as separate pieces, or None when a regex split could differ
        from Hugging Face's: when there are no added tokens, when one added token occurs inside another (Hugging
        Face's added-token trie then drops or merges matches), or when a special token is not an added token (Hugging
        Face keeps such a piece whole).
    """
    if not added or any(a != b and a in b for a in added for b in added):
        return None
    if not set(tokenizer.all_special_tokens).issubset(added):
        return None
    # Longest first, so an alternation tried left to right matches like the leftmost-longest trie.
    return re.compile(
        "(" + "|".join(re.escape(s) for s in sorted(added, key=len, reverse=True)) + ")"
    )


_PREFIX_CACHE_ENV = "TRTLLM_K31_PREFIX_TOKEN_CACHE"
_PREFIX_CACHE_HEAD_CHARS = 256
_PREFIX_CACHE_MIN_CHARS = 1024
_PREFIX_CACHE_MAX_BUCKETS = 64
_PREFIX_CACHE_PER_BUCKET = 4
_PREFIX_CACHE_MAX_TOTAL_CHARS = 128 * 1024 * 1024
_SEGMENT_CACHE_MAX_ENTRIES = 16384
_SEGMENT_CACHE_MAX_TOTAL_CHARS = 128 * 1024 * 1024
_SEGMENT_CACHE_ATTR = "_k31_segment_cache_installed"
_SEGMENT_CACHE_STATE_ATTR = "_k31_segment_cache_state"
_CONV_CACHE_MAX_ENTRIES = 32
_CONV_CACHE_MAX_TOTAL_TOKENS = 32 * 1024 * 1024
_CONV_CACHE_HEADER_MAX_ENTRIES = 32
_CONV_CACHE_FOOTER_MAX_ENTRIES = 64
_CONV_CACHE_STATE_ATTR = "_k31_conv_prefix_cache"
_CONV_CACHE_ALLOWED_KWARGS = frozenset(
    {"thinking_effort", "tool_choice", "response_format", "response_schema"}
)
_CONV_CACHE_EOM_TOKEN = "<|end_of_msg|>"  # nosec B105
_I32_ARRAY_TYPECODE: Optional[str] = "i" if array.array("i").itemsize == 4 else None


@functools.lru_cache(maxsize=16)
def _long_run_pattern(max_consecutive_slice_len: int) -> re.Pattern:
    limit = max_consecutive_slice_len + 1
    return re.compile(rf"(?<!\S)\S{{{limit}}}|(?<!\s)\s{{{limit}}}")


def _to_i32_array(token_ids: Union[List[int], np.ndarray]) -> np.ndarray:
    """Convert a 1-D integer token sequence to a contiguous int32 ndarray."""
    if isinstance(token_ids, np.ndarray):
        if token_ids.dtype == np.int32 and token_ids.flags["C_CONTIGUOUS"]:
            return token_ids
        return np.ascontiguousarray(token_ids, dtype=np.int32)
    if _I32_ARRAY_TYPECODE is not None and type(token_ids) is list:
        try:
            return np.frombuffer(array.array(_I32_ARRAY_TYPECODE, token_ids), dtype=np.int32).copy()
        except (OverflowError, TypeError):
            pass
    return np.asarray(token_ids, dtype=np.int32)


class _UnsnapshottableValue(Exception):
    """Raised when a message contains a mutable or non-primitive object unsafe to cache."""


def _snapshot_value(value: Any) -> Any:
    """Copy dict/list containers while sharing immutable scalar leaves by reference."""
    t = type(value)
    if t is str or t is int or t is float or t is bool or value is None:
        return value
    if t is dict:
        return {k: _snapshot_value(v) for k, v in value.items()}
    if t is list:
        return [_snapshot_value(v) for v in value]
    if t is tuple:
        return tuple(_snapshot_value(v) for v in value)
    raise _UnsnapshottableValue()


def _values_strictly_equal(a: Any, b: Any) -> bool:
    """Compare two snapshotted message values preserving exact scalar types (bool != int)
    and dict key insertion order (which can change rendered JSON text)."""
    if type(a) is not type(b):
        return False
    t = type(a)
    if t is dict:
        if len(a) != len(b):
            return False
        for (ka, va), (kb, vb) in zip(a.items(), b.items()):
            if not _values_strictly_equal(ka, kb) or not _values_strictly_equal(va, vb):
                return False
        return True
    if t is list or t is tuple:
        if len(a) != len(b):
            return False
        return all(_values_strictly_equal(va, vb) for va, vb in zip(a, b))
    if t is float:
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def _canonical_json_key(value: Any) -> Optional[str]:
    """Return a stable canonical JSON string key, or None if not cleanly serializable."""
    if value is None:
        return ""
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _safe_prefix_cut(messages: List[Dict[str, Any]], common_len: int) -> int:
    """Return the largest cut <= common_len whose tail is independent of messages[:cut].

    Tool messages depend on the contiguous tool-result run they belong to and on the
    most recent preceding assistant message's ``tool_calls``. If any tool message
    appears in ``messages[cut:]`` before an assistant message resets ``tool_calls``,
    the cut backs up to include that preceding assistant message (or 0 if none exists).
    """
    if common_len <= 0:
        return 0
    n = len(messages)
    if common_len >= n:
        return n
    cut = common_len
    needs_earlier_assistant = False
    for idx in range(cut, n):
        msg = messages[idx]
        if not isinstance(msg, dict):
            return 0
        role = msg.get("role")
        if role == "assistant":
            break
        if role == "tool":
            needs_earlier_assistant = True
            break
    if needs_earlier_assistant:
        while cut > 0 and (
            not isinstance(messages[cut - 1], dict) or messages[cut - 1].get("role") != "assistant"
        ):
            cut -= 1
        if cut > 0:
            cut -= 1
    return cut


@dataclass(slots=True)
class _ConvCacheEntry:
    header_key: Tuple[Any, ...]
    messages: List[Dict[str, Any]]
    body_ids: np.ndarray
    # msg_end_offsets[i] is the token index after messages[:i] (msg_end_offsets[0] == header_len).
    # None when per-message EOM boundaries could not be aligned 1-to-1; only full-body match applies.
    msg_end_offsets: Optional[List[int]]


class _KimiConversationPrefixCache:
    """Incremental per-conversation prefix cache for Kimi's native ``apply_chat_template``.

    Caches the rendered body tokens (header + messages, without trailing footer/generation prompt)
    as a contiguous ``np.int32`` array with per-message token boundaries. A multi-turn request
    extending or branching from a cached conversation renders and encodes only the new suffix
    messages plus the memoized footer.
    """

    def __init__(self, tokenizer: Any, orig_apply_chat_template: Any) -> None:
        self._orig = orig_apply_chat_template
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _ConvCacheEntry] = OrderedDict()
        self._header_cache: OrderedDict[Tuple[Any, ...], np.ndarray] = OrderedDict()
        self._footer_cache: OrderedDict[Tuple[Any, ...], np.ndarray] = OrderedDict()
        self._total_tokens = 0
        self._next_id = 1
        self._added_len = -1
        self._eom_id = self._resolve_eom_id(tokenizer)
        self.disabled = self._eom_id is None or not self._verify_invariants(tokenizer)

    @staticmethod
    def _resolve_eom_id(tokenizer: Any) -> Optional[int]:
        special = getattr(tokenizer, "special_tokens", None)
        if isinstance(special, dict) and _CONV_CACHE_EOM_TOKEN in special:
            return int(special[_CONV_CACHE_EOM_TOKEN])
        added = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else None
        if isinstance(added, dict) and _CONV_CACHE_EOM_TOKEN in added:
            return int(added[_CONV_CACHE_EOM_TOKEN])
        return None

    def _verify_invariants(self, tokenizer: Any) -> bool:
        """Probe once at setup that header + incremental message body + footer is bit-exact."""
        probe_tools = [
            {
                "type": "function",
                "function": {
                    "name": "probe_tool",
                    "description": "Probe tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            }
        ]
        turn1 = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "probe_tool", "arguments": '{"x": "a"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "probe_tool", "arguments": '{"x": "b"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "name": "probe_tool", "content": "rb"},
            {"role": "tool", "tool_call_id": "c1", "name": "probe_tool", "content": "ra"},
        ]
        turn2 = turn1 + [
            {"role": "assistant", "reasoning_content": "done", "content": "ok"},
            {"role": "user", "content": "next"},
        ]
        try:
            ref1 = self._orig(
                tokenizer,
                turn1,
                tools=probe_tools,
                tokenize=True,
                add_generation_prompt=True,
                thinking=True,
                thinking_effort="max",
            )
            ref2 = self._orig(
                tokenizer,
                turn2,
                tools=probe_tools,
                tokenize=True,
                add_generation_prompt=True,
                thinking=True,
                thinking_effort="max",
                tool_choice="required",
            )
            ref_no_think = self._orig(
                tokenizer,
                turn2,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                thinking=False,
            )
            hdr = self._orig(
                tokenizer,
                [],
                tools=probe_tools,
                tokenize=True,
                add_generation_prompt=False,
                thinking=True,
                thinking_effort="max",
            )
            body1 = self._orig(
                tokenizer,
                turn1,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                thinking=True,
                thinking_effort=None,
            )
            tail2 = self._orig(
                tokenizer,
                turn2[len(turn1) :],
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                thinking=True,
                thinking_effort=None,
            )
            ftr1 = self._orig(
                tokenizer,
                [],
                tools=None,
                tokenize=True,
                add_generation_prompt=True,
                thinking=True,
                thinking_effort=None,
            )
            ftr2 = self._orig(
                tokenizer,
                [],
                tools=None,
                tokenize=True,
                add_generation_prompt=True,
                thinking=True,
                thinking_effort=None,
                tool_choice="required",
            )
            body_nt = self._orig(
                tokenizer,
                turn2,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                thinking=False,
                thinking_effort=None,
            )
            if not (isinstance(ref1, list) and isinstance(hdr, list) and isinstance(body1, list)):
                return False
            if hdr + body1 + ftr1 != ref1:
                return False
            if hdr + body1 + tail2 + ftr2 != ref2:
                return False
            if body_nt != ref_no_think:
                return False
            eom_positions = np.flatnonzero(_to_i32_array(body1) == self._eom_id)
            if len(eom_positions) != len(turn1):
                return False
            return True
        except Exception:
            return False

    def _clear_locked(self, added_len: int) -> None:
        self._entries.clear()
        self._header_cache.clear()
        self._footer_cache.clear()
        self._total_tokens = 0
        self._added_len = added_len

    def _get_header(
        self,
        tokenizer: Any,
        header_key: Tuple[Any, ...],
        tools: Any,
        thinking: bool,
        thinking_effort: Any,
    ) -> np.ndarray:
        with self._lock:
            cached = self._header_cache.get(header_key)
            if cached is not None:
                self._header_cache.move_to_end(header_key)
                return cached
        raw = self._orig(
            tokenizer,
            [],
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
            thinking=thinking,
            thinking_effort=thinking_effort,
        )
        arr = _to_i32_array(raw)
        with self._lock:
            self._header_cache[header_key] = arr
            self._header_cache.move_to_end(header_key)
            while len(self._header_cache) > _CONV_CACHE_HEADER_MAX_ENTRIES:
                self._header_cache.popitem(last=False)
        return arr

    def _get_footer(
        self,
        tokenizer: Any,
        footer_key: Tuple[Any, ...],
        add_generation_prompt: bool,
        thinking: bool,
        footer_kwargs: Dict[str, Any],
    ) -> np.ndarray:
        with self._lock:
            cached = self._footer_cache.get(footer_key)
            if cached is not None:
                self._footer_cache.move_to_end(footer_key)
                return cached
        raw = self._orig(
            tokenizer,
            [],
            tools=None,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            thinking=thinking,
            thinking_effort=None,
            **footer_kwargs,
        )
        arr = _to_i32_array(raw)
        with self._lock:
            self._footer_cache[footer_key] = arr
            self._footer_cache.move_to_end(footer_key)
            while len(self._footer_cache) > _CONV_CACHE_FOOTER_MAX_ENTRIES:
                self._footer_cache.popitem(last=False)
        return arr

    def _match_prefix(
        self,
        header_key: Tuple[Any, ...],
        messages: List[Dict[str, Any]],
    ) -> Tuple[Optional[int], Optional[_ConvCacheEntry], int]:
        """Find the cached entry sharing the deepest safe message prefix with ``messages``."""
        with self._lock:
            candidates = [
                (eid, entry)
                for eid, entry in reversed(self._entries.items())
                if entry.header_key == header_key
            ]
        best_eid: Optional[int] = None
        best_entry: Optional[_ConvCacheEntry] = None
        best_cut = 0
        for eid, entry in candidates:
            entry_msgs = entry.messages
            limit = min(len(messages), len(entry_msgs))
            if limit <= best_cut:
                continue
            # Quick check on the boundary message before comparing from 0: in multi-turn
            # conversations the latest message distinguishes branches sharing a system prompt.
            common = 0
            for idx in range(limit):
                if not _values_strictly_equal(messages[idx], entry_msgs[idx]):
                    break
                common += 1
            if common <= best_cut:
                continue
            # Cut must be independent of the tail in BOTH the incoming conversation AND
            # the cached conversation (e.g. a cached run whose tool results were reordered
            # cannot be sliced mid-run for a shorter incoming prefix).
            cut = min(_safe_prefix_cut(messages, common), _safe_prefix_cut(entry_msgs, common))
            if entry.msg_end_offsets is None and cut < len(entry_msgs):
                continue
            if cut > best_cut:
                best_cut = cut
                best_eid = eid
                best_entry = entry
                if best_cut == len(messages):
                    break
        return best_eid, best_entry, best_cut

    def _store_entry(
        self,
        matched_eid: Optional[int],
        matched_entry: Optional[_ConvCacheEntry],
        cut: int,
        new_entry: _ConvCacheEntry,
    ) -> None:
        new_tokens = int(new_entry.body_ids.size)
        if new_tokens > _CONV_CACHE_MAX_TOTAL_TOKENS:
            return
        with self._lock:
            # Linear continuation replaces the conversation's entry in place; a branch keeps both.
            if (
                matched_eid is not None
                and matched_entry is not None
                and matched_eid in self._entries
                and cut == len(matched_entry.messages)
            ):
                old = self._entries[matched_eid]
                self._total_tokens -= int(old.body_ids.size)
                self._entries[matched_eid] = new_entry
                self._total_tokens += new_tokens
                self._entries.move_to_end(matched_eid)
            else:
                if matched_eid is not None and matched_eid in self._entries:
                    self._entries.move_to_end(matched_eid)
                eid = self._next_id
                self._next_id += 1
                self._entries[eid] = new_entry
                self._total_tokens += new_tokens
            while (
                len(self._entries) > _CONV_CACHE_MAX_ENTRIES
                or self._total_tokens > _CONV_CACHE_MAX_TOTAL_TOKENS
            ) and len(self._entries) > 1:
                _, evicted = self._entries.popitem(last=False)
                self._total_tokens -= int(evicted.body_ids.size)

    def encode_i32(
        self,
        tokenizer: Any,
        conversation: Any,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        thinking: bool = True,
        kwargs: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Return exact int32 token ids for ``conversation``, or None to fall back."""
        if self.disabled:
            return None
        if not isinstance(conversation, list) or not conversation:
            return None
        if not isinstance(conversation[0], dict):
            return None
        if not set(kwargs).issubset(_CONV_CACHE_ALLOWED_KWARGS):
            return None
        added_len = len(tokenizer.get_added_vocab()) if hasattr(tokenizer, "get_added_vocab") else 0
        with self._lock:
            if self._added_len != added_len:
                self._clear_locked(added_len)

        tools_key = _canonical_json_key(tools)
        if tools_key is None:
            return None
        thinking_effort = kwargs.get("thinking_effort", "max")
        header_key = (added_len, tools_key, bool(thinking), thinking_effort)

        footer_kwargs: Dict[str, Any] = {}
        for key in ("tool_choice", "response_format", "response_schema"):
            if key in kwargs:
                footer_kwargs[key] = kwargs[key]
        footer_kwargs_key = _canonical_json_key(footer_kwargs) if footer_kwargs else ""
        if footer_kwargs_key is None:
            return None
        footer_key = (added_len, bool(add_generation_prompt), bool(thinking), footer_kwargs_key)

        matched_eid, matched_entry, cut = self._match_prefix(header_key, conversation)

        if matched_entry is not None and cut > 0:
            prefix_end = (
                int(matched_entry.body_ids.size)
                if matched_entry.msg_end_offsets is None
                else matched_entry.msg_end_offsets[cut]
            )
            prefix_ids = matched_entry.body_ids[:prefix_end]
            prefix_offsets = (
                matched_entry.msg_end_offsets[: cut + 1]
                if matched_entry.msg_end_offsets is not None
                else None
            )
        else:
            prefix_ids = self._get_header(tokenizer, header_key, tools, thinking, thinking_effort)
            prefix_offsets = [int(prefix_ids.size)]
            cut = 0

        tail_msgs = conversation[cut:]
        if tail_msgs:
            tail_raw = self._orig(
                tokenizer,
                tail_msgs,
                tools=None,
                tokenize=True,
                add_generation_prompt=False,
                thinking=thinking,
                thinking_effort=None,
            )
            tail_ids = _to_i32_array(tail_raw)
            if prefix_offsets is not None:
                eom_pos = np.flatnonzero(tail_ids == self._eom_id)
                if len(eom_pos) == len(tail_msgs):
                    base = int(prefix_ids.size)
                    new_offsets: Optional[List[int]] = (
                        prefix_offsets + (eom_pos + (base + 1)).tolist()
                    )
                else:
                    new_offsets = None
            else:
                new_offsets = None
            body_ids = np.concatenate((prefix_ids, tail_ids)) if prefix_ids.size else tail_ids
        else:
            body_ids = prefix_ids
            new_offsets = prefix_offsets

        footer_ids = self._get_footer(
            tokenizer, footer_key, add_generation_prompt, thinking, footer_kwargs
        )
        if footer_ids.size and body_ids.size:
            full_ids = np.concatenate((body_ids, footer_ids))
        elif footer_ids.size:
            full_ids = footer_ids.copy()
        else:
            full_ids = body_ids.copy()

        try:
            if matched_entry is not None and cut > 0:
                snapped_msgs = matched_entry.messages[:cut] + [
                    _snapshot_value(m) for m in tail_msgs
                ]
            else:
                snapped_msgs = [_snapshot_value(m) for m in conversation]
        except _UnsnapshottableValue:
            return full_ids

        self._store_entry(
            matched_eid,
            matched_entry,
            cut,
            _ConvCacheEntry(
                header_key=header_key,
                messages=snapped_msgs,
                body_ids=body_ids,
                msg_end_offsets=new_offsets,
            ),
        )
        return full_ids


def _install_kimi_chat_segment_cache(tokenizer: Any) -> None:
    """Install fast splitting, segment memoization, and incremental conversation caching on Kimi's tokenizer.

    ``serve/render/chat.py`` calls ``tokenizer.apply_chat_template(..., tokenize=True)`` on Kimi's
    Python renderer. Memoizing both per-conversation message prefixes and per-segment encodings
    eliminates redundant multi-turn XTML construction and BPE encoding while remaining bit-exact.
    """
    if not is_kimi_tiktoken_tokenizer(tokenizer):
        return
    cls = type(tokenizer)
    orig = getattr(cls, "_encode_chat_segments", None)
    if orig is None or not callable(orig) or getattr(cls, _SEGMENT_CACHE_ATTR, False):
        return

    orig_split = getattr(cls, "_split_whitespaces_or_nonwhitespaces", None)
    if callable(orig_split):

        @staticmethod
        def _fast_split_whitespaces_or_nonwhitespaces(s: str, max_consecutive_slice_len: int):
            if max_consecutive_slice_len > 0:
                if len(s) <= max_consecutive_slice_len:
                    yield s
                    return
                if _long_run_pattern(max_consecutive_slice_len).search(s) is None:
                    yield s
                    return
            yield from orig_split(s, max_consecutive_slice_len)

        setattr(
            cls,
            "_split_whitespaces_or_nonwhitespaces",
            _fast_split_whitespaces_or_nonwhitespaces,
        )

    def _cached_encode_chat_segments(self, segments) -> List[int]:
        if not KimiPromptEncoder._prefix_cache_enabled() or not hasattr(self, "_encode_text_piece"):
            return orig(self, segments)
        state = getattr(self, _SEGMENT_CACHE_STATE_ATTR, None)
        if state is None:
            state = [threading.Lock(), OrderedDict(), 0, -1]
            setattr(self, _SEGMENT_CACHE_STATE_ATTR, state)
        lock, cache, _, _ = state
        added_len = len(self.get_added_vocab()) if hasattr(self, "get_added_vocab") else 0
        seg_list = segments if isinstance(segments, list) else list(segments)
        max_single = _SEGMENT_CACHE_MAX_TOTAL_CHARS // 2

        # Batch lookup under one lock acquisition rather than per-segment locking.
        results: List[Optional[Tuple[int, ...]]] = [None] * len(seg_list)
        misses: List[Tuple[int, bool, str, int]] = []
        with lock:
            if state[3] != added_len:
                cache.clear()
                state[2] = 0
                state[3] = added_len
            for idx, segment in enumerate(seg_list):
                text = segment.text
                allow_special = bool(segment.allow_special)
                tlen = len(text)
                if tlen > max_single:
                    misses.append((idx, allow_special, text, -1))
                    continue
                key = (allow_special, text)
                cached = cache.get(key)
                if cached is not None:
                    cache.move_to_end(key)
                    results[idx] = cached
                else:
                    misses.append((idx, allow_special, text, tlen))

        if misses:
            newly_encoded: List[Tuple[Tuple[bool, str], Tuple[int, ...], int]] = []
            local_seen: Dict[Tuple[bool, str], Tuple[int, ...]] = {}
            for idx, allow_special, text, tlen in misses:
                if tlen < 0:
                    results[idx] = tuple(
                        self._encode_text_piece(text, allow_special_tokens=allow_special)
                    )
                    continue
                key = (allow_special, text)
                encoded = local_seen.get(key)
                if encoded is None:
                    encoded = tuple(
                        self._encode_text_piece(text, allow_special_tokens=allow_special)
                    )
                    local_seen[key] = encoded
                    newly_encoded.append((key, encoded, tlen))
                results[idx] = encoded
            if newly_encoded:
                with lock:
                    if state[3] == added_len:
                        for key, encoded, tlen in newly_encoded:
                            if key not in cache:
                                cache[key] = encoded
                                state[2] += tlen
                            else:
                                cache.move_to_end(key)
                        while (
                            len(cache) > _SEGMENT_CACHE_MAX_ENTRIES
                            or state[2] > _SEGMENT_CACHE_MAX_TOTAL_CHARS
                        ) and len(cache) > 1:
                            (_, evicted_text), _ = cache.popitem(last=False)
                            state[2] -= len(evicted_text)

        token_ids: List[int] = []
        for piece in results:
            if piece:
                token_ids.extend(piece)
        return token_ids

    setattr(cls, "_encode_chat_segments", _cached_encode_chat_segments)

    orig_apply_chat_template = getattr(cls, "apply_chat_template", None)
    if callable(orig_apply_chat_template):

        def _get_conv_cache(self) -> _KimiConversationPrefixCache:
            conv_cache = getattr(self, _CONV_CACHE_STATE_ATTR, None)
            if conv_cache is None:
                conv_cache = _KimiConversationPrefixCache(self, orig_apply_chat_template)
                setattr(self, _CONV_CACHE_STATE_ATTR, conv_cache)
            return conv_cache

        def _apply_chat_template_i32(
            self,
            conversation,
            tools: Optional[List[Dict[str, Any]]] = None,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            thinking: bool = True,
            padding=False,
            truncation: bool = False,
            max_length: Optional[int] = None,
            return_tensors=None,
            return_dict: bool = False,
            **kwargs,
        ) -> Optional[np.ndarray]:
            if (
                not tokenize
                or not KimiPromptEncoder._prefix_cache_enabled()
                or padding
                or truncation
                or max_length is not None
                or return_tensors is not None
                or return_dict
                or kwargs.get("image_prompts") is not None
            ):
                return None
            return _get_conv_cache(self).encode_i32(
                self,
                conversation,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                thinking=thinking,
                kwargs=kwargs,
            )

        def _cached_apply_chat_template(
            self,
            conversation,
            tools: Optional[List[Dict[str, Any]]] = None,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            thinking: bool = True,
            padding=False,
            truncation: bool = False,
            max_length: Optional[int] = None,
            return_tensors=None,
            return_dict: bool = False,
            **kwargs,
        ):
            arr = _apply_chat_template_i32(
                self,
                conversation,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                thinking=thinking,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                return_tensors=return_tensors,
                return_dict=return_dict,
                **kwargs,
            )
            if arr is not None:
                return arr.tolist()
            return orig_apply_chat_template(
                self,
                conversation,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                thinking=thinking,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                return_tensors=return_tensors,
                return_dict=return_dict,
                **kwargs,
            )

        setattr(cls, "_apply_chat_template_i32", _apply_chat_template_i32)
        setattr(cls, "apply_chat_template", _cached_apply_chat_template)

    setattr(cls, _SEGMENT_CACHE_ATTR, True)


class KimiPromptEncoder:
    """The token ids of a formatted prompt: those of ``tokenizer(text, return_tensors="pt").input_ids[0]``.

    For a Kimi tiktoken tokenizer the text between added tokens is encoded with the tokenizer's native ``encode`` and
    the ids then go through ``prepare_for_model(add_special_tokens=True)``, the step Hugging Face's call ends with, so
    special tokens are added as that call adds them. Multi-turn prompts sharing an added-token-terminated prefix reuse
    the memoized prefix token ids (exact because no added token is a substring of another). Any other tokenizer takes
    Hugging Face's call.

    Args:
        tokenizer: The input processor's tokenizer, a :class:`TransformersTokenizer` or a Hugging Face tokenizer.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._hf_tokenizer = (
            tokenizer.tokenizer if isinstance(tokenizer, TransformersTokenizer) else tokenizer
        )
        # The added vocabulary and its split pattern from the last _added_token_pattern call (None until then).
        self._pattern_cache: Optional[Tuple[Dict[str, int], Optional[re.Pattern]]] = None
        self._prefix_lock = threading.Lock()
        self._prefix_cache: OrderedDict[str, List[Tuple[str, List[int]]]] = OrderedDict()
        self._prefix_total_chars = 0
        _install_kimi_chat_segment_cache(self._hf_tokenizer)

    @staticmethod
    def _prefix_cache_enabled() -> bool:
        return os.environ.get(_PREFIX_CACHE_ENV, "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    def _lookup_prefix(self, text: str) -> Tuple[int, List[int]]:
        if len(text) < _PREFIX_CACHE_MIN_CHARS:
            return 0, []
        head = text[:_PREFIX_CACHE_HEAD_CHARS]
        with self._prefix_lock:
            entries = self._prefix_cache.get(head)
            if not entries:
                return 0, []
            best_len = 0
            best_ids: Optional[List[int]] = None
            for prefix_text, prefix_ids in entries:
                plen = len(prefix_text)
                if plen > best_len and plen <= len(text) and text.startswith(prefix_text):
                    best_len = plen
                    best_ids = prefix_ids
            if best_ids is None:
                return 0, []
            self._prefix_cache.move_to_end(head)
            return best_len, list(best_ids)

    def _store_prefix(self, prefix_text: str, prefix_ids: List[int]) -> None:
        plen = len(prefix_text)
        if plen < _PREFIX_CACHE_MIN_CHARS or plen > _PREFIX_CACHE_MAX_TOTAL_CHARS // 2:
            return
        head = prefix_text[:_PREFIX_CACHE_HEAD_CHARS]
        with self._prefix_lock:
            entries = self._prefix_cache.get(head)
            if entries is None:
                entries = []
                self._prefix_cache[head] = entries
            else:
                for existing_text, _ in entries:
                    if existing_text == prefix_text:
                        self._prefix_cache.move_to_end(head)
                        return
            entries.append((prefix_text, prefix_ids))
            self._prefix_total_chars += plen
            if len(entries) > _PREFIX_CACHE_PER_BUCKET:
                # Keep the longest snapshot plus the most recent branch points.
                entries.sort(key=lambda item: len(item[0]))
                evicted_text, _ = entries.pop(0)
                self._prefix_total_chars -= len(evicted_text)
            self._prefix_cache.move_to_end(head)
            while (
                len(self._prefix_cache) > _PREFIX_CACHE_MAX_BUCKETS
                or self._prefix_total_chars > _PREFIX_CACHE_MAX_TOTAL_CHARS
            ) and len(self._prefix_cache) > 1:
                _, evicted_entries = self._prefix_cache.popitem(last=False)
                for evicted_text, _ in evicted_entries:
                    self._prefix_total_chars -= len(evicted_text)

    def __call__(self, text: str) -> List[int]:
        """Return the token ids of ``text``."""
        tok = self._hf_tokenizer
        split = self._fast_split(text)
        if split is None:
            return _tokenize_text(self._tokenizer, text, return_tensors="pt").input_ids[0].tolist()
        pattern, added = split
        use_cache = self._prefix_cache_enabled()
        matched_len, ids = self._lookup_prefix(text) if use_cache else (0, [])
        suffix = text[matched_len:] if matched_len else text
        # Keep Hugging Face's added-token boundaries: a native encode of the entire string can give a marker string
        # other ids. Track the end of the last matched added token for exact prefix memoization.
        cursor = matched_len
        last_added_end = matched_len
        last_added_id_len = len(ids)
        for piece in pattern.split(suffix):
            if not piece:
                continue
            cursor += len(piece)
            if piece in added:
                ids.append(added[piece])
                last_added_end = cursor
                last_added_id_len = len(ids)
            else:
                ids.extend(tok.encode(piece))
        if use_cache and last_added_end > matched_len and last_added_end >= _PREFIX_CACHE_MIN_CHARS:
            self._store_prefix(text[:last_added_end], list(ids[:last_added_id_len]))
        return tok.prepare_for_model(ids, add_special_tokens=True)["input_ids"]

    def _fast_split(self, text: Any) -> Optional[Tuple[re.Pattern, Dict[str, int]]]:
        """The added-token pattern and added vocabulary to split ``text`` with, or None for Hugging Face's path.

        The guards leave lower-casing, split special tokens and added tokens that strip or match single words to
        Hugging Face.
        """
        tok = self._hf_tokenizer
        if not isinstance(text, str) or not is_kimi_tiktoken_tokenizer(tok):
            return None
        if getattr(tok, "do_lower_case", False) or getattr(tok, "split_special_tokens", False):
            return None
        if any(v.lstrip or v.rstrip or v.single_word for v in tok.added_tokens_decoder.values()):
            return None
        added = tok.get_added_vocab()
        pattern = self._added_token_pattern(added)
        return None if pattern is None else (pattern, added)

    def _added_token_pattern(self, added: Dict[str, int]) -> Optional[re.Pattern]:
        cached = self._pattern_cache
        if cached is None or cached[0] != added:
            # Copy: Hugging Face returns its live added-token dict, which add_tokens mutates in place.
            cached = (dict(added), build_added_token_pattern(self._hf_tokenizer, added))
            self._pattern_cache = cached
            with self._prefix_lock:
                self._prefix_cache.clear()
                self._prefix_total_chars = 0
        return cached[1]
