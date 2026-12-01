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
"""Shared tokenized-prompt multimodal placeholder helpers for Kimi K3 and K3.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from tensorrt_llm.inputs import ExtraProcessedInputs, TextPrompt
from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
from tensorrt_llm.sampling_params import SamplingParams

_DEFAULT_IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
_RESERVED_MEDIA_TOKENS = frozenset(
    {"<|media_begin|>", "<|media_content|>", "<|media_end|>", "<|media_pad|>"}
)
_PREFERRED_SENTINEL_TOKENS = ("<|sep|>", "<|end_of_msg|>", "<|open|>", "<|close|>")


def as_pil_image(image: Union[Image.Image, torch.Tensor, np.ndarray]) -> Image.Image:
    """Return a PIL image for the HF processor; accepts PIL, torch.Tensor, or numpy ndarray."""
    if isinstance(image, torch.Tensor):
        from torchvision.transforms.functional import to_pil_image

        return to_pil_image(image)
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    return image


def _unwrap_tokenizer(tokenizer: Any) -> Any:
    return tokenizer.tokenizer if isinstance(tokenizer, TransformersTokenizer) else tokenizer


def _image_placeholder_str(config: Any) -> str:
    placeholder = getattr(config, "image_placeholder", None)
    return (
        placeholder if isinstance(placeholder, str) and placeholder else _DEFAULT_IMAGE_PLACEHOLDER
    )


def _added_vocab(tokenizer: Any) -> Dict[str, int]:
    inner = _unwrap_tokenizer(tokenizer)
    if inner is None:
        return {}
    get_added = getattr(inner, "get_added_vocab", None)
    if callable(get_added):
        try:
            raw = get_added()
            if isinstance(raw, dict):
                return dict(raw)
        except (AttributeError, NotImplementedError):
            pass
    return {}


def _single_token_id(tokenizer: Any, token_str: str, added: Dict[str, int]) -> Optional[int]:
    if token_str in added and isinstance(added[token_str], int):
        return added[token_str]
    inner = _unwrap_tokenizer(tokenizer)
    if inner is None or not hasattr(inner, "encode"):
        return None
    try:
        ids = list(inner.encode(token_str, add_special_tokens=False))
    except TypeError:
        return None
    return ids[0] if len(ids) == 1 else None


def _select_sentinel(
    tokenizer: Any, image_placeholder: str, pad_id: int, added: Dict[str, int]
) -> Optional[Tuple[str, int]]:
    inner = _unwrap_tokenizer(tokenizer)
    if inner is None:
        return None
    try:
        empty_ids = set(inner.encode("", add_special_tokens=True))
    except (AttributeError, TypeError):
        empty_ids = set()

    raw_specials = getattr(inner, "all_special_tokens", None)
    special_tokens = (
        [t for t in raw_specials if isinstance(t, str)]
        if isinstance(raw_specials, (list, tuple))
        else []
    )
    vocab = set(added) | set(special_tokens)
    ordered = [t for t in _PREFERRED_SENTINEL_TOKENS if t in vocab] + sorted(
        vocab - set(_PREFERRED_SENTINEL_TOKENS)
    )
    for token_str in ordered:
        if not token_str or token_str in _RESERVED_MEDIA_TOKENS or token_str in image_placeholder:
            continue
        tok_id = _single_token_id(inner, token_str, added)
        if tok_id is None or tok_id == pad_id or tok_id in empty_ids:
            continue
        try:
            doubled = list(inner.encode(token_str + token_str, add_special_tokens=False))
        except (AttributeError, TypeError):
            continue
        if doubled == [tok_id, tok_id]:
            return token_str, tok_id
    return None


def _extract_raw_image_blocks(
    processor: Any,
    tokenizer: Any,
    medias: List[Dict[str, Any]],
    image_placeholder: str,
    pad_id: int,
) -> Tuple[Any, List[List[int]]]:
    num_images = len(medias)
    added = _added_vocab(tokenizer)
    begin_id = _single_token_id(tokenizer, "<|media_begin|>", added)
    end_id = _single_token_id(tokenizer, "<|media_end|>", added)

    # Fast single-pass extraction using Kimi's <|media_begin|>...<|media_end|> framing.
    if begin_id is not None and end_id is not None and begin_id != end_id:
        processed = processor(
            medias=medias, text=image_placeholder * num_images, return_tensors="pt"
        )
        raw_ids = processed["input_ids"][0].tolist()
        spans: List[List[int]] = []
        idx = 0
        while idx < len(raw_ids):
            if raw_ids[idx] == begin_id:
                try:
                    end_idx = raw_ids.index(end_id, idx + 1)
                except ValueError:
                    break
                spans.append(raw_ids[idx : end_idx + 1])
                idx = end_idx + 1
            else:
                idx += 1
        if len(spans) == num_images:
            return processed, spans

    if (sentinel := _select_sentinel(tokenizer, image_placeholder, pad_id, added)) is not None:
        sep_str, sep_id = sentinel
        dummy_text = sep_str + sep_str.join([image_placeholder] * num_images) + sep_str
        processed = processor(medias=medias, text=dummy_text, return_tensors="pt")
        raw_ids = processed["input_ids"][0].tolist()
        seps = [i for i, tok in enumerate(raw_ids) if tok == sep_id]
        if len(seps) == num_images + 1:
            return processed, [raw_ids[seps[i] + 1 : seps[i + 1]] for i in range(num_images)]

    raise ValueError(
        f"Could not extract {num_images} image token block(s) from Kimi image processor output"
    )


def _expand_and_splice(
    prompt_token_ids: List[int],
    pad_positions: List[int],
    blocks: List[List[int]],
    tokens_per_media: List[int],
    pad_id: int,
) -> List[int]:
    new_ids: List[int] = []
    prev = 0
    for idx, (pad_pos, block, num_tokens) in enumerate(
        zip(pad_positions, blocks, tokens_per_media)
    ):
        pad_count = block.count(pad_id)
        if pad_count != 1:
            raise ValueError(
                f"Expected exactly 1 <|media_pad|> token in processed Kimi image block {idx}, got {pad_count}"
            )
        new_ids.extend(prompt_token_ids[prev:pad_pos])
        # If the pad is already framed by <|media_end|>, expand it in place to avoid double-framing.
        if block[-1] != pad_id and prompt_token_ids[pad_pos + 1 : pad_pos + 2] == [block[-1]]:
            new_ids.extend([pad_id] * num_tokens)
        else:
            pos = block.index(pad_id)
            new_ids.extend(block[:pos])
            new_ids.extend([pad_id] * num_tokens)
            new_ids.extend(block[pos + 1 :])
        prev = pad_pos + 1
    new_ids.extend(prompt_token_ids[prev:])
    return new_ids


class KimiK3TokenIdExpansionMixin:
    """Shared tokenized-prompt ``<|media_pad|>`` / ``<|kimi_image_placeholder|>`` support."""

    supports_token_id_mm_expansion: ClassVar[bool] = True
    _kimi_model_name: ClassVar[str] = "Kimi K3"
    _config: Any
    _processor: Any
    _media_placeholder_token_id: int

    if TYPE_CHECKING:

        def _detokenize_to_text_prompt(
            self, inputs: TextPrompt, sampling_params: SamplingParams
        ) -> TextPrompt: ...

        def call_with_text_prompt(
            self, inputs: TextPrompt, sampling_params: SamplingParams
        ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]: ...

    def get_alternative_placeholder_token_ids(self, modality: str) -> Tuple[Tuple[int, ...], ...]:
        """Accept canonical single-token ``<|media_pad|>`` placeholders on tokenized image prompts."""
        return ((self._media_placeholder_token_id,),) if modality == "image" else ()

    @torch.inference_mode()
    def call_with_token_ids(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Process pre-tokenized prompts with ``<|media_pad|>`` or ``<|kimi_image_placeholder|>`` markers."""
        prompt_token_ids = list(inputs["prompt_token_ids"])
        mm_data = inputs.get("multi_modal_data", {}) or {}
        unsupported = sorted(
            m
            for m, v in mm_data.items()
            if m != "image" and v is not None and (not isinstance(v, (list, tuple, dict, set)) or v)
        )
        if unsupported:
            raise ValueError(f"{self._kimi_model_name} takes image inputs only, got {unsupported}")
        pad_id = self._media_placeholder_token_id
        raw_images = mm_data.get("image")
        if raw_images is None:
            images: List[Any] = []
        elif isinstance(raw_images, (list, tuple)):
            images = list(raw_images)
        else:
            images = [raw_images]
        if not images:
            if sampling_params is not None and sampling_params.truncate_prompt_tokens is not None:
                prompt_token_ids = prompt_token_ids[-sampling_params.truncate_prompt_tokens :]
            if pad_id in prompt_token_ids:
                raise ValueError("Kimi media placeholder requires a corresponding image")
            return prompt_token_ids, {}

        pad_positions = [i for i, tok in enumerate(prompt_token_ids) if tok == pad_id]
        image_placeholder = _image_placeholder_str(self._config)
        if not pad_positions:
            # Preserve exact text tokenization for prompts using <|kimi_image_placeholder|> text
            # (including BPE merges across adjacent placeholders or punctuation).
            text_inputs = self._detokenize_to_text_prompt(inputs, sampling_params)
            if not isinstance(raw_images, (list, tuple)):
                text_inputs["multi_modal_data"] = {**mm_data, "image": images}
            found = text_inputs["prompt"].count(image_placeholder)
            if found != len(images):
                raise ValueError(
                    f"Found {found} {image_placeholder!r} placeholder(s) for "
                    f"{len(images)} input image(s)."
                )
            return self.call_with_text_prompt(text_inputs, sampling_params)

        if len(pad_positions) != len(images):
            raise ValueError(
                f"Found {len(pad_positions)} <|media_pad|> placeholder token(s) for "
                f"{len(images)} input image(s); prompts using <|media_pad|> (id {pad_id}) "
                f"must use it for every image."
            )

        medias = [{"type": "image", "image": as_pil_image(img)} for img in images]
        processed, blocks = _extract_raw_image_blocks(
            self._processor, getattr(self, "_tokenizer", None), medias, image_placeholder, pad_id
        )
        grid_thws = processed.get("grid_thws", processed.get("image_grid_thw"))
        if grid_thws is None or len(grid_thws) != len(images):
            raise ValueError("Kimi image processor must return one grid per input image")
        vision_cfg = getattr(self._config, "vision_config", self._config)
        merge_k = (
            vision_cfg.get("merge_kernel_size")
            if isinstance(vision_cfg, dict)
            else getattr(vision_cfg, "merge_kernel_size", None)
        )
        kh, kw = (
            (2, 2)
            if merge_k is None
            else (
                (merge_k, merge_k)
                if isinstance(merge_k, int)
                else (int(merge_k[0]), int(merge_k[1]))
            )
        )
        tokens_per_media = [(h // kh) * (w // kw) for _, h, w in grid_thws.tolist()]
        new_ids = _expand_and_splice(
            prompt_token_ids, pad_positions, blocks, tokens_per_media, pad_id
        )
        multimodal_data: Dict[str, Any] = {}
        if (pixel_values := processed.get("pixel_values")) is not None:
            multimodal_data["image"] = {"pixel_values": pixel_values, "image_grid_thw": grid_thws}
        return new_ids, {"multimodal_data": multimodal_data}
