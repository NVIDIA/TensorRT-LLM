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

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image

from tensorrt_llm.inputs import ExtraProcessedInputs, TextPrompt
from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
from tensorrt_llm.sampling_params import SamplingParams

_DEFAULT_IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
_RESERVED_MEDIA_TOKENS = frozenset(
    {
        "<|media_begin|>",
        "<|media_content|>",
        "<|media_end|>",
        "<|media_pad|>",
    }
)
_PREFERRED_SENTINEL_TOKENS = (
    "<|sep|>",
    "<|end_of_msg|>",
    "<|open|>",
    "<|close|>",
)


def as_pil_image(image: Union[Image.Image, torch.Tensor]) -> Image.Image:
    """Return the PIL image the HF processor accepts; the serving media loader yields tensors."""
    if isinstance(image, torch.Tensor):
        from torchvision.transforms.functional import to_pil_image

        return to_pil_image(image)
    return image


def resolve_merge_kernel_size(config: Any) -> Tuple[int, int]:
    """Return the encoder patch-merger kernel ``(kh, kw)`` from the vision config."""
    vision_cfg = getattr(config, "vision_config", config)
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


def _image_placeholder_str(config: Any) -> str:
    """Return the checkpoint's raw-text image placeholder string."""
    placeholder = getattr(config, "image_placeholder", None)
    if isinstance(placeholder, str) and placeholder:
        return placeholder
    return _DEFAULT_IMAGE_PLACEHOLDER


def _to_id_list(ids: Any) -> List[int]:
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def _encode_without_special_tokens(tokenizer: Any, text: str) -> List[int]:
    if tokenizer is None:
        return []
    if hasattr(tokenizer, "encode"):
        try:
            return list(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return list(tokenizer.encode(text))
    return _to_id_list(tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0])


def _find_image_placeholder_spans(
    prompt_token_ids: List[int],
    num_images: int,
    pad_id: int,
    native_ids: Tuple[int, ...],
    image_placeholder: str,
) -> List[Tuple[int, int]]:
    """Locate one placeholder span per image in ``prompt_token_ids``.

    Accepts either canonical single-token ``<|media_pad|>`` placeholders or
    tokenized ``<|kimi_image_placeholder|>`` sequences. When any ``<|media_pad|>``
    token is present, only ``<|media_pad|>`` tokens are treated as structural
    placeholders so literal placeholder text in user content is left untouched.
    """
    pad_positions: List[int] = []
    start = 0
    while True:
        try:
            pos = prompt_token_ids.index(pad_id, start)
        except ValueError:
            break
        pad_positions.append(pos)
        start = pos + 1

    if pad_positions:
        if len(pad_positions) != num_images:
            raise ValueError(
                f"Found {len(pad_positions)} <|media_pad|> placeholder token(s) for "
                f"{num_images} input image(s)."
            )
        return [(pos, pos + 1) for pos in pad_positions]

    spans: List[Tuple[int, int]] = []
    if native_ids:
        seq_len = len(native_ids)
        first_tok = native_ids[0]
        start = 0
        limit = len(prompt_token_ids) - seq_len
        while start <= limit:
            try:
                pos = prompt_token_ids.index(first_tok, start, limit + 1)
            except ValueError:
                break
            if tuple(prompt_token_ids[pos : pos + seq_len]) == native_ids:
                spans.append((pos, pos + seq_len))
                start = pos + seq_len
            else:
                start = pos + 1

    if len(spans) != num_images:
        raise ValueError(
            f"Found {len(spans)} image placeholder(s) for {num_images} input image(s). "
            f"Expected {num_images} <|media_pad|> (id {pad_id}) or "
            f"{image_placeholder!r} placeholder(s)."
        )
    return spans


def _select_sentinel_token(
    tokenizer: Any,
    image_placeholder: str,
    media_placeholder_token_id: int,
) -> Optional[Tuple[str, int]]:
    """Pick a single-token special delimiter that cannot appear in image framing or BOS/EOS."""
    if tokenizer is None:
        return None
    inner_tok = tokenizer.tokenizer if isinstance(tokenizer, TransformersTokenizer) else tokenizer
    try:
        empty_special_ids = set(tokenizer.encode("", add_special_tokens=True))
    except (AttributeError, TypeError):
        empty_special_ids = set()

    added_vocab: Dict[str, int] = {}
    for tok in (tokenizer, inner_tok):
        get_added = getattr(tok, "get_added_vocab", None)
        if callable(get_added):
            try:
                added_vocab.update(get_added() or {})
            except (AttributeError, NotImplementedError):
                pass
    special_tokens: List[str] = []
    for tok in (tokenizer, inner_tok):
        raw_specials = getattr(tok, "all_special_tokens", None)
        if raw_specials:
            special_tokens.extend(t for t in raw_specials if isinstance(t, str))

    candidates: List[str] = []
    seen: set[str] = set()
    available = set(added_vocab) | set(special_tokens)
    for token_str in _PREFERRED_SENTINEL_TOKENS:
        if token_str in available and token_str not in seen:
            candidates.append(token_str)
            seen.add(token_str)
    for token_str in sorted(set(special_tokens)) + sorted(added_vocab):
        if token_str not in seen:
            candidates.append(token_str)
            seen.add(token_str)

    for token_str in candidates:
        if not token_str or token_str in _RESERVED_MEDIA_TOKENS or token_str in image_placeholder:
            continue
        single = _encode_without_special_tokens(tokenizer, token_str)
        if (
            len(single) != 1
            or single[0] == media_placeholder_token_id
            or single[0] in empty_special_ids
        ):
            continue
        doubled = _encode_without_special_tokens(tokenizer, token_str + token_str)
        if doubled == [single[0], single[0]]:
            return token_str, single[0]
    return None


def _strip_tokenizer_special_wrapper(raw_ids: List[int], tokenizer: Any) -> List[int]:
    """Strip any leading BOS / trailing EOS that ``tokenizer(..., add_special_tokens=True)`` adds."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return raw_ids
    try:
        probe_plain = list(tokenizer.encode("a", add_special_tokens=False))
        probe_wrapped = list(tokenizer.encode("a", add_special_tokens=True))
    except TypeError:
        return raw_ids
    if not probe_plain or len(probe_wrapped) <= len(probe_plain):
        return raw_ids
    for start in range(len(probe_wrapped) - len(probe_plain) + 1):
        if probe_wrapped[start : start + len(probe_plain)] == probe_plain:
            prefix = probe_wrapped[:start]
            suffix = probe_wrapped[start + len(probe_plain) :]
            begin = len(prefix) if prefix and raw_ids[: len(prefix)] == prefix else 0
            end = len(raw_ids)
            if suffix and end - begin >= len(suffix) and raw_ids[end - len(suffix) : end] == suffix:
                end -= len(suffix)
            return raw_ids[begin:end]
    return raw_ids


def _extract_raw_image_blocks(
    processor: Any,
    tokenizer: Any,
    medias: List[Dict[str, Any]],
    image_placeholder: str,
    media_placeholder_token_id: int,
) -> Tuple[Any, List[List[int]]]:
    """Run the HF processor on ``medias`` and return ``(processed, per_image_blocks)``."""
    num_images = len(medias)
    sentinel = _select_sentinel_token(tokenizer, image_placeholder, media_placeholder_token_id)
    if sentinel is not None:
        sep_str, sep_id = sentinel
        dummy_text = sep_str + sep_str.join([image_placeholder] * num_images) + sep_str
        processed = processor(medias=medias, text=dummy_text, return_tensors="pt")
        raw_ids = _to_id_list(processed["input_ids"][0])
        sep_positions = [idx for idx, tok in enumerate(raw_ids) if tok == sep_id]
        if len(sep_positions) == num_images + 1:
            blocks = [
                raw_ids[sep_positions[i] + 1 : sep_positions[i + 1]] for i in range(num_images)
            ]
            return processed, blocks

    processed = processor(medias=medias, text=image_placeholder * num_images, return_tensors="pt")
    raw_ids = _to_id_list(processed["input_ids"][0])

    if tokenizer is not None:
        begin_ids = _encode_without_special_tokens(tokenizer, "<|media_begin|>")
        end_ids = _encode_without_special_tokens(tokenizer, "<|media_end|>")
        if len(begin_ids) == 1 and len(end_ids) == 1 and begin_ids[0] != end_ids[0]:
            begin_id, end_id = begin_ids[0], end_ids[0]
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

    stripped = _strip_tokenizer_special_wrapper(raw_ids, tokenizer)
    if num_images == 1 and stripped.count(media_placeholder_token_id) == 1:
        return processed, [stripped]
    if stripped == [media_placeholder_token_id] * num_images:
        return processed, [[media_placeholder_token_id] for _ in range(num_images)]
    raise ValueError(
        f"Could not extract {num_images} image token block(s) from Kimi image processor output"
    )


def _expand_image_blocks(
    blocks: List[List[int]],
    tokens_per_media: List[int],
    media_placeholder_token_id: int,
) -> List[List[int]]:
    """Repeat the single ``<|media_pad|>`` in each image block to its output-embedding count."""
    expanded_blocks: List[List[int]] = []
    for image_idx, (block, num_tokens) in enumerate(zip(blocks, tokens_per_media)):
        pad_count = block.count(media_placeholder_token_id)
        if pad_count != 1:
            raise ValueError(
                f"Expected exactly 1 <|media_pad|> token in processed Kimi image block "
                f"{image_idx}, got {pad_count}"
            )
        pos = block.index(media_placeholder_token_id)
        expanded_blocks.append(
            block[:pos] + [media_placeholder_token_id] * num_tokens + block[pos + 1 :]
        )
    return expanded_blocks


def _splice_token_spans(
    prompt_token_ids: List[int],
    spans: List[Tuple[int, int]],
    replacements: List[List[int]],
) -> List[int]:
    """Replace each ``(start, end)`` span in ``prompt_token_ids`` with its expanded block."""
    new_ids: List[int] = []
    prev = 0
    for (span_start, span_end), block in zip(spans, replacements):
        new_ids.extend(prompt_token_ids[prev:span_start])
        new_ids.extend(block)
        prev = span_end
    new_ids.extend(prompt_token_ids[prev:])
    return new_ids


def kimi_k3_text_with_mm_placeholders(
    config: Any,
    mm_counts: Dict[str, int],
    *,
    model_name: str = "Kimi K3",
) -> str:
    """Build minimal placeholder text for Kimi K3 / K3.1 image-only inputs."""
    unsupported = sorted(
        modality for modality, count in mm_counts.items() if modality != "image" and count
    )
    if unsupported:
        raise ValueError(f"{model_name} takes image inputs only, got {unsupported}")
    return _image_placeholder_str(config) * mm_counts.get("image", 0)


def kimi_k3_expand_prompt_token_ids_for_mm(
    *,
    prompt_token_ids: List[int],
    num_mm_tokens_per_placeholder: List[int],
    config: Any,
    tokenizer: Any,
    processor: Any,
    media_placeholder_token_id: int,
    mm_data: Optional[Dict[str, Any]] = None,
    model_name: str = "Kimi K3",
) -> Tuple[List[int], Optional[Dict[str, Dict[str, Any]]]]:
    """Expand ``<|media_pad|>`` or ``<|kimi_image_placeholder|>`` spans in ``prompt_token_ids``."""
    mm_data = mm_data or {}
    unsupported = sorted(
        modality for modality, items in mm_data.items() if modality != "image" and items
    )
    if unsupported:
        raise ValueError(f"{model_name} takes image inputs only, got {unsupported}")

    num_images = len(num_mm_tokens_per_placeholder)
    if num_images == 0:
        if media_placeholder_token_id in prompt_token_ids:
            raise ValueError("Kimi media placeholder requires a corresponding image")
        return list(prompt_token_ids), None

    image_placeholder = _image_placeholder_str(config)
    native_ids = tuple(_encode_without_special_tokens(tokenizer, image_placeholder))
    spans = _find_image_placeholder_spans(
        prompt_token_ids,
        num_images,
        media_placeholder_token_id,
        native_ids,
        image_placeholder,
    )

    images = mm_data.get("image") or []
    if not isinstance(images, (list, tuple)):
        images = [images]
    if images:
        if len(images) != num_images:
            raise ValueError(f"Expected {num_images} images for token expansion, got {len(images)}")
        medias = [{"type": "image", "image": as_pil_image(img)} for img in images]
        _, blocks = _extract_raw_image_blocks(
            processor, tokenizer, medias, image_placeholder, media_placeholder_token_id
        )
        expanded_blocks = _expand_image_blocks(
            blocks, num_mm_tokens_per_placeholder, media_placeholder_token_id
        )
    else:
        expanded_blocks = [[media_placeholder_token_id] * n for n in num_mm_tokens_per_placeholder]

    return _splice_token_spans(prompt_token_ids, spans, expanded_blocks), None


def kimi_k3_call_with_token_ids(
    *,
    inputs: TextPrompt,
    sampling_params: SamplingParams,
    config: Any,
    tokenizer: Any,
    processor: Any,
    media_placeholder_token_id: int,
    model_name: str = "Kimi K3",
) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
    """Process pre-tokenized Kimi K3 / K3.1 prompts without detokenizing user text."""
    prompt_token_ids = list(inputs["prompt_token_ids"])
    mm_data = inputs.get("multi_modal_data", {}) or {}
    unsupported = sorted(
        modality for modality, items in mm_data.items() if modality != "image" and items
    )
    if unsupported:
        raise ValueError(f"{model_name} takes image inputs only, got {unsupported}")

    images = mm_data.get("image") or []
    if not isinstance(images, (list, tuple)):
        images = [images]

    if not images:
        if sampling_params is not None and sampling_params.truncate_prompt_tokens is not None:
            prompt_token_ids = prompt_token_ids[-sampling_params.truncate_prompt_tokens :]
        if media_placeholder_token_id in prompt_token_ids:
            raise ValueError("Kimi media placeholder requires a corresponding image")
        return prompt_token_ids, {}

    image_placeholder = _image_placeholder_str(config)
    native_ids = tuple(_encode_without_special_tokens(tokenizer, image_placeholder))
    spans = _find_image_placeholder_spans(
        prompt_token_ids,
        len(images),
        media_placeholder_token_id,
        native_ids,
        image_placeholder,
    )

    medias = [{"type": "image", "image": as_pil_image(img)} for img in images]
    processed, blocks = _extract_raw_image_blocks(
        processor, tokenizer, medias, image_placeholder, media_placeholder_token_id
    )

    grid_thws = processed.get("grid_thws", processed.get("image_grid_thw"))
    if grid_thws is None or len(grid_thws) != len(images):
        raise ValueError("Kimi image processor must return one grid per input image")
    merge_kh, merge_kw = resolve_merge_kernel_size(config)
    tokens_per_media = [(h // merge_kh) * (w // merge_kw) for _, h, w in grid_thws.tolist()]
    expanded_blocks = _expand_image_blocks(blocks, tokens_per_media, media_placeholder_token_id)
    new_ids = _splice_token_spans(prompt_token_ids, spans, expanded_blocks)

    multimodal_data: Dict[str, Any] = {}
    pixel_values = processed.get("pixel_values")
    if pixel_values is not None:
        multimodal_data["image"] = {
            "pixel_values": pixel_values,
            "image_grid_thw": grid_thws,
        }

    return new_ids, {"multimodal_data": multimodal_data}
