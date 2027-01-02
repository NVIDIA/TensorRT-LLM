# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 image encoder and text-model integration."""

import copy
from typing import Any, Dict, Optional, Sequence

import torch
from torch import nn
from transformers import PreTrainedModel

from tensorrt_llm.inputs import (
    ContentFormat,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalPlaceholderMetadata,
    register_input_processor,
)
from tensorrt_llm.inputs.multimodal import MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalParams

from ..model_config import ModelConfig
from .deepseek_v41_processor import IMAGE_PLACEHOLDER, DeepseekV41InputProcessor
from .deepseek_v41_vision import DeepseekV41Aligner, DeepseekV41VisionModel
from .modeling_deepseekv41 import DeepseekV41ForCausalLM
from .modeling_multimodal_mixin import (
    EncoderGroup,
    MultimodalModelMixin,
    encode_multimodal_by_groups,
)
from .modeling_utils import register_auto_model


@register_auto_model("DeepseekV41ForConditionalGeneration")
@register_input_processor(
    DeepseekV41InputProcessor,
    model_type="deepseek_v41",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={"image": IMAGE_PLACEHOLDER},
        content_format=ContentFormat.STRING,
        interleave_placeholders=True,
        placeholders_separator="",
    ),
)
class DeepseekV41ForConditionalGeneration(MultimodalModelMixin, PreTrainedModel):
    """Add vision, alignment, and image separators to the V4.1 text model.

    Attention, Engram, and DSpark remain in the text model.
    """

    model_specific_llm_args = DeepseekV41ForCausalLM.model_specific_llm_args

    # The vision encoder calls SDPA directly.
    supported_encoder_attention_backends = {"vision": frozenset()}

    def __init__(self, model_config: ModelConfig) -> None:
        config = model_config.pretrained_config
        super().__init__(config)
        self.model_config = model_config
        self.image_token_id = config.image_token_id
        text_model_config = copy.deepcopy(model_config)
        text_config = text_model_config.pretrained_config
        text_config.architectures = ["DeepseekV41ForCausalLM"]
        text_config.text_config.use_vision_bias = True
        object.__setattr__(text_model_config, "extra_attrs", model_config.extra_attrs)
        self.llm = DeepseekV41ForCausalLM(text_model_config)
        # Re-share the attention registry after the text constructor clones configs.
        model_config.extra_attrs.update(self.llm.model_config.extra_attrs)
        self.llm.model_config.extra_attrs = model_config.extra_attrs
        self.vision = None
        self.aligner = None
        if not model_config.disable_mm_encoder:
            self.vision = self._cast_multimodal_encoder_dtype(
                DeepseekV41VisionModel(config.vision_config), self.embedding_dtype
            )
            self.aligner = self._cast_multimodal_encoder_dtype(
                DeepseekV41Aligner(config.vision_config, self.embedding_dim), self.embedding_dtype
            )
            for name in ("image_start", "image_end", "image_newline"):
                self.register_parameter(
                    name, nn.Parameter(torch.empty(self.embedding_dim, dtype=self.embedding_dtype))
                )

    @property
    def samples_from_vocab_shards(self) -> bool:
        return self.llm.samples_from_vocab_shards

    @property
    def model(self):
        return self.llm.model

    @property
    def lm_head(self):
        return self.llm.lm_head

    @property
    def draft_config(self):
        return self.llm.draft_config

    @property
    def draft_model(self):
        return self.llm.draft_model

    @property
    def embedding_dim(self) -> int:
        return self.config.hidden_size

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.text_embedding_layer.weight.dtype

    @property
    def multimodal_token_ids(self):
        return torch.tensor([self.image_token_id], dtype=torch.int32, device="cpu")

    @property
    def mm_token_ids(self):
        return self.multimodal_token_ids

    @property
    def multimodal_data_device_paths(self) -> list[str]:
        return ["image.pixel_values", "multimodal_embedding"]

    @classmethod
    def get_model_defaults(cls, llm_args):
        return DeepseekV41ForCausalLM.get_model_defaults(llm_args)

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None):
        return DeepseekV41ForCausalLM.get_preferred_kv_cache_manager_version(pretrained_config)

    @classmethod
    def get_preferred_transceiver_runtime(cls, pretrained_config=None):
        return DeepseekV41ForCausalLM.get_preferred_transceiver_runtime(pretrained_config)

    def register_cuda_graph_pre_replay_hooks(self, runner) -> None:
        self.llm.register_cuda_graph_pre_replay_hooks(runner)

    def prepare_adp_inputs(
        self, attn_metadata, *, all_token_states_required: bool, requests=None
    ) -> None:
        self.llm.prepare_adp_inputs(
            attn_metadata,
            all_token_states_required=all_token_states_required,
            requests=requests,
        )

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids=frozenset()
    ) -> None:
        self.llm.prepare_request_inputs(
            scheduled_requests, attn_metadata, promoted_context_request_ids
        )

    def prepare_disagg_generation_request(self, request) -> None:
        self.llm.prepare_disagg_generation_request(request)

    def prepare_attention_layouts(self, tp_mapping):
        return self.llm.prepare_attention_layouts(tp_mapping)

    def prepare_role_switch(self) -> dict:
        """Drain the language model's request history."""
        return self.llm.prepare_role_switch()

    def release_request_state(self, request_id: int) -> None:
        self.llm.release_request_state(request_id)

    def load_draft_weights(self, weights, weight_mapper=None) -> None:
        self.llm.load_draft_weights(weights, weight_mapper=weight_mapper)

    def post_load_weights(self) -> None:
        self.llm.post_load_weights()

    def load_weights(
        self,
        weights: Dict[str, Any],
        weight_mapper: Optional[Any] = None,
        allow_partial_loading: bool = False,
    ) -> None:
        """Load vision/aligner/separator weights and delegate language weights to ``self.llm``.

        Args:
            weights: Mapping of checkpoint keys to tensors or lazy slices.
            weight_mapper: Optional checkpoint weight mapper (unused; preserved for hook parity).
            allow_partial_loading: Allow updating a subset of weights in place during refit
                without requiring absent vision or language tensors.
        """
        if self.vision is not None and (
            not allow_partial_loading
            or any(
                key.startswith(("vision.", "aligner."))
                or key in ("image_start", "image_end", "image_newline")
                for key in weights
            )
        ):
            device = self.text_embedding_layer.weight.device
            if device.type == "meta":
                device = torch.device("cuda", torch.cuda.current_device())

            def load_image_weight(
                key: str, shape: tuple[int, ...], dtype: torch.dtype
            ) -> torch.Tensor:
                if key not in weights:
                    raise ValueError(f"Missing DeepSeek-V4.1 image weight: {key}")
                value = weights[key]
                if not isinstance(value, torch.Tensor):
                    value = value[:]
                if value.shape != shape:
                    raise ValueError(f"DeepSeek-V4.1 image weight shape mismatch: {key}")
                return value.to(device=device, dtype=dtype)

            for prefix, module in (("vision", self.vision), ("aligner", self.aligner)):
                sd = module.state_dict()
                if allow_partial_loading:
                    unknown = sorted(
                        key
                        for key in weights
                        if key.startswith(f"{prefix}.") and key[len(prefix) + 1 :] not in sd
                    )
                    if unknown:
                        raise ValueError(
                            f"Unknown DeepSeek-V4.1 {prefix} checkpoint keys: {unknown[:8]}"
                        )
                state = {
                    name: load_image_weight(f"{prefix}.{name}", target.shape, target.dtype)
                    for name, target in sd.items()
                    if not allow_partial_loading or f"{prefix}.{name}" in weights
                }
                if state:
                    module.load_state_dict(
                        state,
                        strict=not allow_partial_loading,
                        assign=not allow_partial_loading,
                    )
            for name in ("image_start", "image_end", "image_newline"):
                if allow_partial_loading and name not in weights:
                    continue
                value = load_image_weight(name, (self.embedding_dim,), self.embedding_dtype)
                existing = getattr(self, name, None)
                if (
                    allow_partial_loading
                    and isinstance(existing, nn.Parameter)
                    and not existing.is_meta
                ):
                    existing.data.copy_(value)
                else:
                    setattr(self, name, nn.Parameter(value))
        # Preserve lazy checkpoint metadata and consumable-weight ownership.
        self.llm.load_weights(weights, allow_partial_loading=allow_partial_loading)

    def _encode_images(self, pixel_values, image_grid_hw, llm_grid_hw):
        height, width = image_grid_hw
        grid_height, grid_width = llm_grid_hw
        features = self.vision(pixel_values, height, width)
        features = self.aligner(features, height, width)
        batch, count, hidden = features.shape
        if count != grid_height * grid_width:
            raise ValueError("DeepSeek-V4.1 image grid does not match its placeholder span")
        newline = self.image_newline.to(features.dtype).expand(batch, 1, hidden)
        pieces = [self.image_start.to(features.dtype).expand(batch, 1, hidden)]
        for scanline in features.reshape(batch, grid_height, grid_width, hidden).unbind(1):
            pieces.extend((scanline, newline))
        pieces.append(self.image_end.to(features.dtype).expand(batch, 1, hidden))
        return torch.cat(pieces, dim=1).flatten(0, 1)

    def encode_multimodal_inputs(
        self, multimodal_params: Sequence[MultimodalParams]
    ) -> torch.Tensor:
        if self.vision is None or self.aligner is None:
            raise ValueError("Raw images require a local DeepSeek-V4.1 vision encoder")
        views = []
        device = self.text_embedding_layer.weight.device
        partitions = {
            "image": {
                "pixel_values": MultimodalItemPartition.batched(),
                # Each view holds one image, so its grid belongs to the whole view.
                "image_grid_hw": MultimodalItemPartition.shared(),
                "llm_grid_hw": MultimodalItemPartition.shared(),
            }
        }
        for param in multimodal_params:
            image = param.multimodal_data["image"]
            # Rotary positions and spatial downsampling depend on both grid dimensions.
            for pixels, grid, llm_grid, length in zip(
                image["pixel_values"],
                image["image_grid_hw"],
                image["llm_grid_hw"],
                image["num_tokens"],
                strict=True,
            ):
                rows, columns = llm_grid
                if length != rows * (columns + 1) + 2:
                    raise ValueError("DeepSeek-V4.1 image grid does not match its placeholder span")
                pixels = pixels.to(device=device, dtype=self.embedding_dtype)
                views.append(
                    MultimodalParams(
                        multimodal_data={
                            "image": {
                                "pixel_values": pixels.flatten(1).unsqueeze(0),
                                "image_grid_hw": grid,
                                "llm_grid_hw": llm_grid,
                            },
                            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                                [("image", 0)],
                                encoder_token_lengths=[pixels.shape[0]],
                                output_embedding_lengths=[length],
                                input_partitions=partitions,
                            ),
                        }
                    )
                )
        if not views:
            raise ValueError("No images supplied to DeepSeek-V4.1 encoder")
        group = EncoderGroup(("image",), self._encode_images)
        return encode_multimodal_by_groups((group,), views, self)

    def get_language_model_extra_forward_kwargs(
        self, *, raw_input_ids, position_ids, mm_inputs, **forward_kwargs
    ) -> dict:
        image_mask = None
        if mm_inputs.inputs_embeds is not None and forward_kwargs.get("multimodal_params"):
            indices = forward_kwargs.get("mm_token_indices")
            if indices is None:
                raise ValueError("DeepSeek-V4.1 requires active mm_token_indices for image inputs")
            image_mask = torch.zeros(
                mm_inputs.inputs_embeds.shape[0],
                dtype=torch.bool,
                device=mm_inputs.inputs_embeds.device,
            )
            image_mask[indices] = True
        return {
            "orig_input_ids": raw_input_ids,
            "image_mask": image_mask,
            "spec_metadata": forward_kwargs.get("spec_metadata"),
            "resource_manager": forward_kwargs.get("resource_manager"),
            # Preserve Encoder recovery information for the text backbone.
            "context_requests": forward_kwargs.get("context_requests"),
        }
