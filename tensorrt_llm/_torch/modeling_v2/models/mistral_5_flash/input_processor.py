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
"""Tekken v15 multimodal input processor for Mistral 5 Flash."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.models.modeling_mistral import MistralNativeInputProcessor
from tensorrt_llm.inputs.content_format import ContentFormat
from tensorrt_llm.inputs.data import TextPrompt, TokensPrompt
from tensorrt_llm.inputs.multimodal import (
    MultimodalInputLayout,
    MultimodalItemMetadata,
    MultimodalParams,
)
from tensorrt_llm.inputs.registry import (
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
)

PLACEHOLDER_METADATA = MultimodalPlaceholderMetadata(
    placeholder_map={"image": "[IMG]"},
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
    content_format=ContentFormat.OPENAI,
)


class Mistral5FlashInputProcessor(MistralNativeInputProcessor):
    """Tekken v15 native image-grid input processor for Mistral 5 Flash.

    Uses ``tekken.json`` directly through ``MistralTokenizer`` and
    ``MistralCommonImageProcessor`` without requiring a ``processor_config.json``.
    """

    support_mm_disagg = True

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: Any = None,
        trust_remote_code: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_path=model_path,
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )

    def _has_vision_encoder(self) -> bool:
        return getattr(self._config, "vision_config", None) is not None

    def _resolve_image_control_ids(self) -> tuple[int, int, int]:
        """Return ``(image_token_id, image_break_token_id, image_end_token_id)``."""
        vision = getattr(self._config, "vision_config", None)
        if vision is not None:
            return (
                int(vision.image_token_id),
                int(vision.image_break_token_id),
                int(vision.image_end_token_id),
            )
        return (
            int(self.processor.image_token_id),
            int(self.processor.image_break_token_id),
            int(self.processor.image_end_token_id),
        )

    @staticmethod
    def _locate_image_blocks(
        token_ids: Sequence[int],
        image_token_id: int,
        image_break_token_id: int,
        image_end_token_id: int,
    ) -> list[tuple[int, int]]:
        """Locate complete native image grids, including row and end delimiters."""
        blocks: list[tuple[int, int]] = []
        begin: int | None = None
        for index, token in enumerate(token_ids):
            if token == image_token_id:
                if begin is None:
                    begin = index
            elif token == image_end_token_id:
                if begin is None:
                    raise ValueError("Image end token without an image grid")
                blocks.append((begin, index + 1))
                begin = None
            elif token == image_break_token_id:
                if begin is None:
                    raise ValueError("Image row delimiter without an image grid")
            elif begin is not None:
                raise ValueError("Text token inside an incomplete image grid")
        if begin is not None:
            raise ValueError("Image grid is missing its end token")
        return blocks

    def _encode_text_with_placeholders(self, text_prompt: str, image_token_id: int) -> list[int]:
        """Encode a text prompt and preserve each ``[IMG]`` marker as one token ID."""
        encoder = getattr(self.tokenizer, "transformers_tokenizer", None) or self.tokenizer

        def _encode_piece(piece: str, *, add_special_tokens: bool) -> list[int]:
            try:
                ids = encoder.encode(piece, add_special_tokens=add_special_tokens)
            except TypeError:
                ids = encoder.encode(piece)
            return [int(tok) for tok in ids]

        if "[IMG]" not in text_prompt:
            return _encode_piece(text_prompt, add_special_tokens=True)

        parts = text_prompt.split("[IMG]")
        token_ids: list[int] = []
        for idx, part in enumerate(parts):
            if part or idx == 0:
                token_ids.extend(_encode_piece(part, add_special_tokens=(idx == 0)))
            if idx + 1 < len(parts):
                token_ids.append(image_token_id)
        return token_ids

    def build_disagg_prefill_multimodal_inputs(
        self,
        inputs: Union[TextPrompt, TokensPrompt],
        mm_handles: List[Dict[str, Any]],
        *,
        mm_hashes: list[list[int]] | None = None,
        encoder_inputs: Optional[MultimodalInputLayout] = None,
    ) -> tuple[list[int], MultimodalParams]:
        """Build disaggregated prefill inputs from encoder embedding handles.

        Accepts either an exported ``MultimodalInputLayout`` from the encoder
        worker or a prompt containing native Pixtral grids or ``[IMG]``
        placeholders.
        """
        if not isinstance(mm_handles, list):
            raise TypeError("mm_handles must be a list")

        expected_hidden_size = int(self._config.get_text_config().hidden_size)
        embedding_lengths: list[int] = []
        for idx, mm_handle in enumerate(mm_handles):
            if not isinstance(mm_handle, dict) or "tensor_size" not in mm_handle:
                raise ValueError(f"Multimodal embedding handle {idx} must include tensor_size")
            tensor_size = mm_handle["tensor_size"]
            if len(tensor_size) != 2:
                raise ValueError(
                    f"Multimodal embedding {idx} must be rank 2, got tensor_size={tensor_size}"
                )
            num_tokens, hidden_size = int(tensor_size[0]), int(tensor_size[1])
            if num_tokens <= 0:
                raise ValueError(
                    f"Multimodal embedding {idx} must have positive token count, got {num_tokens}"
                )
            if hidden_size != expected_hidden_size:
                raise RuntimeError(
                    f"Expected multimodal embedding {idx} to have hidden size "
                    f"{expected_hidden_size}, got {hidden_size}."
                )
            embedding_lengths.append(num_tokens)

        item_refs = [("image", i) for i in range(len(mm_handles))]

        if encoder_inputs is not None:
            if encoder_inputs.multimodal_embedding_lengths != embedding_lengths:
                raise ValueError("Encoder layout embedding lengths do not match embedding handles")
            layout = copy.deepcopy(encoder_inputs)
            if layout.item_types is not None and any(
                item_type != 0 for item_type in layout.item_types
            ):
                raise ValueError("Mistral 5 Flash encoder layout supports only image items")
            params = MultimodalParams.from_embeddings(
                mm_handles,
                MultimodalItemMetadata(
                    item_refs,
                    output_embedding_lengths=layout.multimodal_embedding_lengths,
                ),
                multimodal_hashes=mm_hashes,
                multimodal_lengths=layout.multimodal_lengths,
                multimodal_positions=layout.multimodal_positions,
                multimodal_item_run_cu_offsets=layout.multimodal_item_run_cu_offsets,
                multimodal_run_positions=layout.multimodal_run_positions,
                multimodal_run_lengths=layout.multimodal_run_lengths,
                special_token_offsets=layout.special_token_offsets,
            )
            return list(layout.prompt_token_ids), params

        image_token_id, image_break_token_id, image_end_token_id = self._resolve_image_control_ids()
        prompt_token_ids = inputs.get("prompt_token_ids")
        text_prompt = inputs.get("prompt")
        if prompt_token_ids is not None:
            token_ids = [int(tok) for tok in prompt_token_ids]
        elif text_prompt:
            token_ids = self._encode_text_with_placeholders(text_prompt, image_token_id)
        else:
            raise ValueError("Text prompt, prompt_token_ids, or encoder_inputs is required")

        delimiters = (image_break_token_id, image_end_token_id)
        if any(tok in delimiters for tok in token_ids):
            blocks = self._locate_image_blocks(
                token_ids, image_token_id, image_break_token_id, image_end_token_id
            )
            if len(blocks) != len(mm_handles):
                raise ValueError(
                    f"Image token grid count ({len(blocks)}) does not match "
                    f"multimodal embedding handles ({len(mm_handles)})"
                )
            multimodal_positions: list[int] = []
            multimodal_lengths: list[int] = []
            special_token_offsets: list[int] = []
            mm_cursor = 0
            for idx, (begin, end) in enumerate(blocks):
                span = token_ids[begin:end]
                embed_slots = sum(1 for tok in span if tok == image_token_id)
                if embed_slots != embedding_lengths[idx]:
                    raise ValueError(
                        f"Image grid {idx} has {embed_slots} [IMG] slots, but handle "
                        f"provides {embedding_lengths[idx]} embeddings"
                    )
                for tok in span:
                    if tok in delimiters:
                        special_token_offsets.append(mm_cursor)
                    mm_cursor += 1
                multimodal_positions.append(begin)
                multimodal_lengths.append(end - begin)
            expanded_ids = token_ids
        else:
            placeholder_count = token_ids.count(image_token_id)
            if placeholder_count != len(mm_handles):
                raise ValueError(
                    f"Image placeholder count ({placeholder_count}) does not match "
                    f"multimodal embedding handles ({len(mm_handles)})"
                )
            expanded_ids = []
            multimodal_positions = []
            multimodal_lengths = []
            special_token_offsets = []
            img_idx = 0
            for tok in token_ids:
                if tok == image_token_id:
                    length = embedding_lengths[img_idx]
                    multimodal_positions.append(len(expanded_ids))
                    multimodal_lengths.append(length)
                    expanded_ids.extend([image_token_id] * length)
                    img_idx += 1
                else:
                    expanded_ids.append(tok)

        params = MultimodalParams.from_embeddings(
            mm_handles,
            MultimodalItemMetadata(item_refs, output_embedding_lengths=embedding_lengths),
            multimodal_hashes=mm_hashes,
            multimodal_lengths=multimodal_lengths,
            multimodal_positions=multimodal_positions,
            multimodal_item_run_cu_offsets=list(range(len(mm_handles) + 1)),
            multimodal_run_positions=multimodal_positions,
            multimodal_run_lengths=multimodal_lengths,
            special_token_offsets=special_token_offsets or None,
        )
        return expanded_ids, params

    def get_mm_token_ids(self) -> torch.Tensor:
        vision = getattr(self._config, "vision_config", None)
        if vision is not None:
            return torch.tensor(
                [
                    vision.image_token_id,
                    vision.image_break_token_id,
                    vision.image_end_token_id,
                ]
            )
        return super().get_mm_token_ids()

    def get_mm_special_token_ids(self) -> torch.Tensor:
        vision = getattr(self._config, "vision_config", None)
        if vision is not None:
            return torch.tensor(
                [
                    vision.image_break_token_id,
                    vision.image_end_token_id,
                ]
            )
        return super().get_mm_special_token_ids()

    def get_mm_framing_token_ids(
        self,
    ) -> dict[str, tuple[list[list[int]], list[list[int]]]]:
        """Return image framing token IDs (no opening token; closed by ``[IMG_END]``)."""
        _, _, image_end_token_id = self._resolve_image_control_ids()
        return {"image": ([[]], [[image_end_token_id]])}
