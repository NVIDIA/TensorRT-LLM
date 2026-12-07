# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fuse projected visual rows into the shared text decoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutConfig
from tensorrt_llm.inputs.registry import register_input_processor

from .input_processor import PLACEHOLDER_METADATA, ShortcutInputProcessor
from .vision import ShortcutVisionFrontend, axial_cos_sin_table


class _TokenEmbeddings:
    def __init__(self, decoder: Any) -> None:
        self.decoder = decoder

    @property
    def num_embeddings(self) -> int:
        return self.decoder.w["embed"].shape[0]

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.long(), self.decoder.w["embed"])


@register_input_processor(
    ShortcutInputProcessor, NemotronShortcutConfig.model_type, PLACEHOLDER_METADATA
)
class ShortcutMedia:
    supported_encoder_attention_backends = {"vision": frozenset()}
    supports_mm_encoder_item_scheduling = False
    multimodal_data_device_paths = ("image.patches", "video.patches")

    def __init__(self, model_config: Any) -> None:
        super().__init__(model_config)
        media = model_config.pretrained_config.get_media_config()
        self._disable_mm_encoder = bool(getattr(model_config, "disable_mm_encoder", False))
        mapping = getattr(model_config, "mapping", None)
        is_first_pp = True if mapping is None else mapping.is_first_pp_rank()
        self.vision = (
            None
            if (self._disable_mm_encoder or not is_first_pp)
            else ShortcutVisionFrontend(model_config.copy_with(pretrained_config=media))
        )
        self.dtype = getattr(model_config, "torch_dtype", None) or self.model.w["embed"].dtype
        self._token_embeddings = _TokenEmbeddings(self.model) if is_first_pp else None
        self._image_token_ids = torch.tensor([media.image_token_id], dtype=torch.int, device="cpu")

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        return self._image_token_ids

    @property
    def text_embedding_layer(self) -> _TokenEmbeddings:
        return self._token_embeddings

    @property
    def embedding_dim(self) -> int:
        return self.model.hidden

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.dtype

    def validate_request(self, request: Any) -> None:
        """Reject media at admission when this deployment has no vision encoder."""
        if (
            self.vision is not None
            or not getattr(self.model, "is_first_pp", True)
            or getattr(request, "is_generation_only_request", False)
        ):
            return
        data = getattr(request, "py_multimodal_data", None) or {}
        media = [kind for kind in ("image", "video") if data.get(kind) is not None]
        if media:
            raise ValueError(
                "Visual inputs are not supported with disable_mm_encoder=True; "
                f"the request carries {' and '.join(media)} input."
            )

    def encode_multimodal_inputs(self, multimodal_params: Sequence[Any]) -> list[torch.Tensor]:
        if self.vision is None:
            raise ValueError("Visual inputs are not supported with disable_mm_encoder=True.")
        return self.vision(multimodal_params, self.text_embedding_layer)

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        super().load_weights(weights, *args, **kwargs)
        if self.vision is not None:
            self.vision.load_weights(weights)

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        if self.vision is not None:
            with torch.device(self.vision.w["patch"].device):
                self.vision.rotary_table = axial_cos_sin_table(
                    self.vision.side, self.vision.head_dim, self.vision.theta
                )

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        lora_params: Any = None,
        **kwargs: Any,
    ) -> Any:
        params = kwargs.pop("multimodal_params", None)
        if params and getattr(self.model, "is_first_pp", True):
            if self.vision is None:
                raise ValueError("Visual inputs are not supported with disable_mm_encoder=True.")
            prepared = self.prepare_multimodal_inputs(
                input_ids=input_ids,
                positions=position_ids,
                multimodal_params=params,
                num_context_requests=attn_metadata.num_contexts,
                attn_metadata=attn_metadata,
                **kwargs,
            )
            if prepared.inputs_embeds is not None:
                if inputs_embeds is not None:
                    raise ValueError("Both visual inputs and input embeddings were provided.")
                inputs_embeds = prepared.inputs_embeds
        return super().forward(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds,
            return_context_logits,
            spec_metadata,
            lora_params,
            **kwargs,
        )
