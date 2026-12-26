# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import dataclasses
from typing import (TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence,
                    Tuple)

import numpy as np
import torch
import torchvision
from mistral_common.tokens.tokenizers.multimodal import ImageEncoder
from PIL import Image
from torch import nn
from transformers import (AutoProcessor, AutoTokenizer, Mistral3Config,
                          MistralConfig, PretrainedConfig, PreTrainedModel)
from transformers.activations import ACT2FN

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends.interface import (
    PositionalEmbeddingParams, RopeParams)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_pixtral
from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import \
    MistralTokenizer
from tensorrt_llm._torch.models.checkpoints.mistral.weight_mapper import \
    MistralWeightMapper
from tensorrt_llm._torch.models.modeling_mistral_large3 import (
    Mistral3Gate, MistralLarge3ForCausalLM)
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    EncoderGroup, MultimodalModelMixin, PreparedLlmInputs,
    make_multimodal_encoder_model_config)
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    _MULTIMODAL_ENV_NAME, _is_mm_disagg)
from tensorrt_llm._torch.models.modeling_utils import (DecoderModel,
                                                       DecoderModelForCausalLM,
                                                       _load_weights_impl,
                                                       filter_weights,
                                                       register_auto_model)
from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.peft.lora.ownership import DecoderLoraOwner
from tensorrt_llm._torch.speculative import SpecMetadata
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
from tensorrt_llm.inputs import (BaseMultimodalDummyInputsBuilder,
                                 BaseMultimodalInputProcessor, ContentFormat,
                                 ExtraProcessedInputs,
                                 MultimodalPlaceholderMetadata,
                                 MultimodalPlaceholderPlacement, TextPrompt,
                                 register_input_processor)
from tensorrt_llm.inputs.media_io import convert_image_mode
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalItemMetadata,
    MultimodalItemPartition, MultimodalParams)
from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY
from tensorrt_llm.llmapi import SamplingParams
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from mistral_common.tokens.tokenizers.instruct import InstructTokenizerBase
    from transformers.models.pixtral.image_processing_pixtral import \
        PixtralImageProcessor
    from transformers.models.pixtral.processing_pixtral import PixtralProcessor

    class _PixtralProcessor(PixtralProcessor):
        image_processor: PixtralImageProcessor


def _extract_llama_4_scaling_params(
    config: PretrainedConfig,
) -> Tuple[Optional[float], Optional[int]]:
    """Extract (beta, original_max_position_embeddings) for Ministral 3 llama_4_scaling."""
    beta = None
    orig_max_pos = None

    # Mistral native params.json format (via mistral/config_loader.py).
    llama_4_scaling = getattr(config, "llama_4_scaling", None)
    if llama_4_scaling is not None:
        if isinstance(llama_4_scaling, Mapping):
            beta = llama_4_scaling.get("beta")
            orig_max_pos = llama_4_scaling.get("original_max_position_embeddings")
        else:
            beta = getattr(llama_4_scaling, "beta", None)
            orig_max_pos = getattr(
                llama_4_scaling, "original_max_position_embeddings", None
            )

    # Hugging Face config.json format (e.g. Ministral3Config / Mistral3Config.text_config).
    if beta is None or orig_max_pos is None:
        for attr in ("rope_parameters", "rope_scaling"):
            rope_cfg = getattr(config, attr, None)
            if isinstance(rope_cfg, Mapping):
                if beta is None:
                    beta = rope_cfg.get("llama_4_scaling_beta")
                if orig_max_pos is None:
                    orig_max_pos = rope_cfg.get("original_max_position_embeddings")

    # Fallback if RopeParams.from_config(config) already copied rope keys onto config.
    if beta is None:
        beta = getattr(config, "llama_4_scaling_beta", None)
    if orig_max_pos is None:
        orig_max_pos = getattr(config, "original_max_position_embeddings", None)

    if beta is None or beta == 0 or orig_max_pos is None or orig_max_pos <= 0:
        return None, None
    return float(beta), int(orig_max_pos)


class MistralAttention(Attention):

    def __init__(
        self,
        model_config: ModelConfig[MistralConfig],
        layer_idx: int | None = None,
    ):
        config = model_config.pretrained_config
        rope_params = RopeParams.from_config(config)

        if rope_params.scale_type == RotaryScalingType.yarn:
            pos_embd_params = PositionalEmbeddingParams(
                type=PositionEmbeddingType.yarn,
                rope=rope_params,
                is_neox=False)
        else:
            pos_embd_params = PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=rope_params,
            )

        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=pos_embd_params,
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
        )

        # Per-layer sliding window attention.
        # Ministral uses layer_types to mark sliding vs full attention layers.
        # Mistral (without layer_types) applies SWA uniformly to all layers.
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None and layer_idx is not None:
            is_sliding = layer_types[layer_idx] == "sliding_attention"
            self.attention_window_size = config.sliding_window if is_sliding else None
        else:
            self.attention_window_size = getattr(config, "sliding_window", None)

        (
            self.llama_4_scaling_beta,
            self.llama_4_scaling_original_max_position_embeddings,
        ) = _extract_llama_4_scaling_params(config)

    def _apply_llama_4_scaling(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.llama_4_scaling_beta is None or position_ids is None:
            return q, k, v

        positions = position_ids.to(device=q.device, dtype=torch.float32)
        scale = (
            1.0
            + self.llama_4_scaling_beta
            * torch.log(
                1.0
                + torch.floor(
                    positions / self.llama_4_scaling_original_max_position_embeddings
                )
            )
        ).to(dtype=q.dtype)
        scale = scale.reshape(*q.shape[:-1], 1)

        if k is None and v is None:
            # Fused QKV layout: scale only the Q slice. RoPE is linear in Q, so
            # scaling before fused RoPE in TrtllmAttention matches post-RoPE scaling.
            if q.requires_grad:
                q = torch.cat([q[..., :self.q_size] * scale, q[..., self.q_size:]], dim=-1)
            else:
                q[..., :self.q_size].mul_(scale)
        else:
            q = q * scale
        return q, k, v

    def apply_rope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
    ):
        q, k, v = super().apply_rope(q, k, v, position_ids)
        return self._apply_llama_4_scaling(q, k, v, position_ids)

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        if (
            self.rope_fusion
            and self.llama_4_scaling_beta is not None
            and getattr(attn_metadata, "is_spec_dec_dynamic_tree", False)
            and getattr(attn_metadata, "use_spec_decoding", False)
            and getattr(attn_metadata, "spec_decoding_position_offsets", None)
            is not None
            and attn_metadata.spec_decoding_position_offsets.dim() == 1
            and position_ids is not None
        ):
            position_ids = self._adjust_position_ids_for_spec_dec(
                position_ids.clone(), attn_metadata
            )
        return super().forward(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            attention_window_size=self.attention_window_size,
            **kwargs,
        )


class MistralDecoderLayer(DecoderLayer):

    def __init__(
        self,
        model_config: ModelConfig[MistralConfig],
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        super().__init__()
        config = model_config.pretrained_config
        self.layer_idx = layer_idx

        self.self_attn = MistralAttention(
            model_config,
            layer_idx=layer_idx,
        )

        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bias=False,
            dtype=config.torch_dtype,
            config=model_config,
        )
        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: torch.Tensor | None = None,
        spec_metadata: SpecMetadata | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)

        # Self Attention
        hidden_states = self.self_attn(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            **kwargs,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if spec_metadata is not None:
            spec_metadata.maybe_capture_hidden_states(self.layer_idx,
                                                      hidden_states, residual)
        return hidden_states, residual


class MistralModel(DecoderModel):

    def __init__(self, model_config: ModelConfig[MistralConfig]):
        super().__init__(model_config)
        config = self.model_config.pretrained_config

        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=model_config.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=True,
        )
        self.layers = nn.ModuleList([
            MistralDecoderLayer(
                model_config,
                layer_idx,
            ) for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        spec_metadata: SpecMetadata | None = None,
        lora_params: Any | None = None,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds

        residual = None
        for decoder_layer in self.layers:
            hidden_states, residual = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                residual=residual,
                spec_metadata=spec_metadata,
                lora_params=lora_params,
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


@register_auto_model("MistralForCausalLM")
class MistralForCausalLM(DecoderModelForCausalLM[MistralModel, MistralConfig]):

    supports_prompt_embeds = True

    def __init__(
        self,
        model_config: ModelConfig[MistralConfig],
    ):
        super().__init__(
            MistralModel(model_config),
            config=model_config,
            hidden_size=model_config.pretrained_config.hidden_size,
            vocab_size=model_config.pretrained_config.vocab_size,
        )

    def load_weights(self, weights: Dict, weight_mapper=None, *args, **kwargs):
        if weight_mapper and type(weight_mapper) is MistralWeightMapper:
            weight_mapper.permute_qk(weights=weights, config=self.config)
            super().load_weights(weights,
                                 weight_mapper=weight_mapper,
                                 params_map=weight_mapper.mistral_llm_mapping)
        else:
            super().load_weights(weights,
                                 weight_mapper=weight_mapper,
                                 *args,
                                 **kwargs)


class MistralCommonImageProcessor:

    def __init__(self, tokenizer: MistralTokenizer, dtype) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.dtype = dtype

    @property
    def image_processor(self) -> ImageEncoder:
        instruct: InstructTokenizerBase = self.tokenizer.instruct
        image_encoder = instruct.mm_encoder
        assert isinstance(image_encoder, ImageEncoder)
        return image_encoder

    @property
    def image_break_id(self) -> int:
        return self.image_processor.special_ids.img_break

    @property
    def image_break_token_id(self) -> int:
        return self.image_break_id

    @property
    def image_token_id(self) -> int:
        return self.image_processor.special_ids.img

    @property
    def image_end_id(self) -> int:
        return self.image_processor.special_ids.img_end

    @property
    def image_end_token_id(self):
        return self.image_end_id

    @property
    def image_size(self) -> int:
        return self.image_processor.mm_config.max_image_size

    @property
    def patch_size(self) -> int:
        return self.image_processor.mm_config.image_patch_size

    def _get_num_multimodal_tokens(self, image_sizes):
        return {
            "num_image_tokens":
            [self.get_num_tokens_per_image(size) for size in image_sizes]
        }

    def get_num_tokens_per_image(self, image_size):
        h, w = image_size
        ncols, nrows = self.image_processor._image_to_num_tokens(
            Image.new("RGB", (w, h)))
        return ncols * nrows + nrows

    @staticmethod
    def to_pil_image(image) -> Image.Image:
        """An image as the media loaders hand it over -- a PIL image, a ``(C, H, W)``
        tensor (float in [0, 1] for the ``"pt"`` format, or uint8) or a uint8
        ``(H, W, C)`` array (``"np"``) -- as the PIL image mistral-common encodes.

        A float tensor's values are 8-bit levels divided by 255; they are
        rounded back to those levels.
        """
        if isinstance(image, Image.Image):
            return image
        if isinstance(image, torch.Tensor):
            pixels = image.detach().cpu()
            if pixels.is_floating_point():
                pixels = (pixels.float() * 255.0).round_().clamp_(0, 255)
            array = pixels.to(torch.uint8).permute(1, 2, 0).numpy()
        elif isinstance(image, np.ndarray):
            array = image.astype(np.uint8, copy=False)
        else:
            raise TypeError(
                f"unsupported image type {type(image).__name__}; expected a PIL "
                "image, a (C, H, W) tensor or a (H, W, C) uint8 array")
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        return Image.fromarray(np.ascontiguousarray(array))

    @staticmethod
    def pil_image_size(image: Any) -> Tuple[int, int]:
        """The ``(width, height)`` of an image in any form ``to_pil_image`` takes."""
        if isinstance(image, Image.Image):
            return image.size
        if isinstance(image, torch.Tensor) and image.ndim == 3:
            return int(image.shape[2]), int(image.shape[1])
        if isinstance(image, np.ndarray) and image.ndim in (2, 3):
            return int(image.shape[1]), int(image.shape[0])
        raise TypeError(
            f"unsupported image {type(image).__name__}; expected a PIL image, "
            "a (C, H, W) tensor or a (H, W, C) array")

    @staticmethod
    def image_list(images: Any) -> List[Any]:
        """``images`` as a list: one image, a list or tuple of them, or none."""
        if images is None:
            return []
        return list(images) if isinstance(images, (list, tuple)) else [images]

    def __call__(self,
                 text: str,
                 images: Optional[Sequence[Any]] = None,
                 **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Tokenize one user turn of ``text`` and its images with mistral-common.

        The images go where ``text`` has ``[IMG]`` markers, one per image, or
        after the text when it has none. mistral-common resizes and
        normalizes each image as loaded. Images of different sizes are padded
        to one batch; ``image_sizes`` keeps each one's size.
        """
        from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import \
            ChatCompletionRequest

        images = self.image_list(images)
        image_chunks = [
            ImageChunk(
                image=convert_image_mode(self.to_pil_image(image), "RGB"))
            for image in images
        ]
        if "[IMG]" in text:
            parts = text.split("[IMG]")
            if len(parts) != len(images) + 1:
                raise ValueError(
                    "Image placeholder count does not match images")
            content = []
            for index, part in enumerate(parts):
                if part:
                    content.append(TextChunk(text=part))
                if index < len(image_chunks):
                    content.append(image_chunks[index])
        else:
            content = [TextChunk(text=text), *image_chunks]
        encoded = self.tokenizer.mistral.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=content)]))
        processed = {"input_ids": torch.tensor([encoded.tokens])}
        if encoded.images:
            pixel_values, image_sizes = Mistral3VLM.batch_pixel_values([
                torch.as_tensor(image, dtype=self.dtype).unsqueeze(0)
                for image in encoded.images
            ], [
                torch.tensor([list(image.shape[-2:])])
                for image in encoded.images
            ])
            processed.update({
                "pixel_values": pixel_values,
                "image_sizes": image_sizes,
            })
        return processed


_MISTRAL_IMAGE_PARTITIONS = {
    "pixel_values": MultimodalItemPartition.batched(),
    "image_sizes": MultimodalItemPartition.batched(),
}


class MistralPixtralEncoderContract:
    """MM encoder item-scheduling contract for Pixtral-based Mistral VLMs.

    `Mistral3VLM` declares `supports_mm_encoder_item_scheduling` on the *model*
    class, but the engine requires the contract from the input processor, which
    `create_input_processor` picks from `checkpoint_format` alone. Both Mistral
    frontends drive the same `PixtralVisionModel` + `Mistral3MultiModalProjector`,
    so this geometry belongs to the checkpoint rather than to the preprocessing
    frontend; sharing it keeps the capability and the requirement together.

    Mixed into processors supplying `config`/`processor`/`dtype`. The
    mistral-native frontend serves every native checkpoint, including ones with
    no vision encoder at all, so each entry point reports no encoder workload
    when the config carries no `vision_config`.
    """

    if TYPE_CHECKING:
        config: PretrainedConfig
        processor: _PixtralProcessor | MistralCommonImageProcessor
        dtype: torch.dtype

    def _has_vision_encoder(self) -> bool:
        """Whether this checkpoint carries a Pixtral vision encoder.

        ``MistralConfigLoader`` synthesizes ``vision_config`` only for vision
        checkpoints, so its absence means the encoder geometry below is
        meaningless for this checkpoint.
        """
        return getattr(self.config, "vision_config", None) is not None

    # ------------------------------------------------------------------
    # Deterministic dummy sizing for KV-cache encoder profiling.
    #
    # These power the modality-agnostic dummy contract
    # (``get_mm_max_tokens_per_item`` / ``get_dummy_mm_data``) and
    # are deliberately kept separate from the hashing path: the hashing path
    # (``get_num_tokens_per_image``) keeps using the processor's LLM-side
    # token count (Pixtral grid + ``[IMG_BREAK]``/``[IMG_END]`` framing), while
    # encoder profiling needs the ViT attention-sequence length (pre-merge patch
    # count). Different units, so the dummy path uses the private ``_vit_*``
    # helpers below.
    # ------------------------------------------------------------------
    def _vision_geometry(self) -> Tuple[int, int, int, int]:
        """``(patch_size, spatial_merge_size, num_channels, max_image_size)``,
        read from the processor (mistral_common) or the HF ``vision_config``."""

        vcfg = self.config.vision_config
        proc = self.processor
        patch = getattr(proc, "patch_size", None) or vcfg.patch_size
        max_size = getattr(proc, "image_size", None) or getattr(
            vcfg, "image_size", None)
        merge = (getattr(self.config, "spatial_merge_size", None)
                 or vcfg.spatial_merge_size)
        channels = getattr(vcfg, "num_channels", None) or 3
        return int(patch), int(merge), int(channels), int(max_size)

    @staticmethod
    def _vit_tokens(*, width: int, height: int, patch: int) -> int:
        """ViT attention-sequence length (pre-merge patches) for a patch-aligned
        image -- the encoder-side unit matching ``encoder_max_num_tokens``."""
        return (height // patch) * (width // patch)

    def get_size_for_max_tokens(self, *, max_tokens: int) -> Dict[str, int]:
        """Largest square image (aligned to ``patch * spatial_merge_size`` so the
        projector's merge tiles evenly, capped at ``max_image_size``) whose ViT
        patch count is ``<= max_tokens``."""
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        patch, merge, _, max_size = self._vision_geometry()
        unit = patch * merge
        edge = (max_size // unit) * unit
        while edge > unit and self._vit_tokens(
                width=edge, height=edge, patch=patch) > max_tokens:
            edge -= unit
        return {"width": edge, "height": edge, "num_frames": 1}

    def _dummy_mm_data_for_size(
        self,
        *,
        width: int,
        height: int,
        num_images: int = 1,
        dtype: torch.dtype | None = None,
    ) -> Dict[str, Any]:
        """Build processed Pixtral vision tensors of the requested geometry.

        Image-only: Pixtral has no temporal axis, so there is no frame count
        to take here (contrast the Qwen helper, which grids over frames).
        """
        _, _, channels, _ = self._vision_geometry()
        num_images = max(num_images, 1)
        pixel_values = torch.zeros(
            (num_images, channels, height, width),
            dtype=dtype or self.dtype,
        )
        data = {
            "image": {
                "pixel_values": pixel_values,
                "image_sizes": [[height, width]] * num_images,
            }
        }
        data[
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = self._build_mm_item_metadata(
                [], data)
        return data

    def _build_mm_item_metadata(
        self,
        _prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
    ) -> Optional[MultimodalItemMetadata]:
        """Return Pixtral image items and physical ViT patch counts."""
        if not self._has_vision_encoder():
            return None
        image_data = multimodal_data.get("image")
        if not isinstance(image_data, dict):
            return None
        image_sizes = image_data.get("image_sizes")
        if image_sizes is None:
            return None
        patch, merge, _, _ = self._vision_geometry()
        encoder_token_lengths = [
            self._vit_tokens(width=int(width), height=int(height), patch=patch)
            for height, width in image_sizes
        ]
        min_tokens_per_image = merge * merge
        if any(token_length < min_tokens_per_image or token_length %
               min_tokens_per_image for token_length in encoder_token_lengths):
            raise ValueError(
                "Processed Mistral image geometry must contain a nonempty "
                f"multiple of {min_tokens_per_image} encoder tokens")
        item_refs = [("image", item_idx)
                     for item_idx in range(len(encoder_token_lengths))]
        tile = patch * merge
        return MultimodalItemMetadata(
            item_refs=item_refs,
            encoder_token_lengths=encoder_token_lengths,
            output_embedding_lengths=[
                (int(height) // tile) * (int(width) // tile)
                for height, width in image_sizes
            ],
            input_partitions={"image": _MISTRAL_IMAGE_PARTITIONS.copy()})

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        metadata = (
            self._build_mm_item_metadata(prompt_token_ids, multimodal_data)
            if multimodal_data.get("multimodal_embedding") is None else None)
        return metadata if metadata is not None else super(
        ).get_mm_item_metadata(prompt_token_ids, multimodal_data, mm_item_order)

    def get_mm_max_tokens_per_item(
        self,
        max_num_encoder_tokens: Optional[int] = None,
    ) -> Dict[str, int]:
        """Return the largest legal Pixtral image encoder item size."""
        if not self._has_vision_encoder():
            return {}
        patch, merge, _, max_size = self._vision_geometry()
        unit = patch * merge
        edge = max((max_size // unit) * unit, unit)
        max_image_tokens = self._vit_tokens(width=edge,
                                            height=edge,
                                            patch=patch)
        token_budget = (max_num_encoder_tokens if max_num_encoder_tokens
                        is not None else max_image_tokens)
        size = self.get_size_for_max_tokens(max_tokens=token_budget)
        encoder_tokens = self._vit_tokens(width=size["width"],
                                          height=size["height"],
                                          patch=patch)
        if encoder_tokens > token_budget:
            return {}
        return {"image": encoder_tokens}

    def get_max_mm_encoder_output_embeddings(
            self, max_num_encoder_tokens: int) -> Optional[int]:
        """Bound post-merger embeddings from one Pixtral encoder iteration."""
        if not self._has_vision_encoder():
            return None
        _, merge, _, _ = self._vision_geometry()
        return max_num_encoder_tokens // (merge * merge)

    def get_mm_encoder_attention_metadata_capacity(
            self, max_num_tokens: int) -> Optional[Dict[str, int]]:
        """Bound Pixtral contexts by the physical-token budget."""
        if not self._has_vision_encoder():
            return None
        _, merge, _, _ = self._vision_geometry()
        min_tokens_per_image = merge * merge
        return {"attention": max(1, max_num_tokens // min_tokens_per_image)}

    def get_dummy_mm_data(
        self,
        *,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: torch.dtype | None = None,
    ) -> Dict[str, Any]:
        """Build processed Pixtral tensors for profiler-selected images."""
        if max_num_encoder_tokens <= 0:
            raise ValueError("max_num_encoder_tokens must be positive")
        if not self._has_vision_encoder():
            raise NotImplementedError(
                "Checkpoint has no vision encoder; cannot build dummy "
                "multimodal data")
        unsupported_modalities = set(mm_counts) - {"image"}
        if unsupported_modalities:
            raise ValueError("Pixtral cannot build dummy data for modalities "
                             f"{sorted(unsupported_modalities)}")
        num_images = mm_counts.get("image", 0)
        if num_images < 0:
            raise ValueError("Multimodal item counts must be nonnegative; got "
                             f"{num_images} for image")
        if num_images == 0:
            return {}

        patch, _, _, _ = self._vision_geometry()
        size = self.get_size_for_max_tokens(max_tokens=max_num_encoder_tokens)
        tokens_per_image = self._vit_tokens(width=size["width"],
                                            height=size["height"],
                                            patch=patch)
        if num_images * tokens_per_image > max_num_encoder_tokens:
            raise ValueError("Requested multimodal dummy items exceed "
                             f"max_num_encoder_tokens={max_num_encoder_tokens}")
        return self._dummy_mm_data_for_size(
            width=size["width"],
            height=size["height"],
            num_images=num_images,
            dtype=dtype,
        )


class MistralHFInputProcessor(MistralPixtralEncoderContract,
                              BaseMultimodalInputProcessor,
                              BaseMultimodalDummyInputsBuilder):
    """Input processor for Mistral VLM checkpoints in HuggingFace format."""

    def __init__(self,
                 model_path: str,
                 config: PretrainedConfig,
                 tokenizer: AutoTokenizer,
                 trust_remote_code: bool = True,
                 **kwargs):
        super().__init__(model_path=model_path,
                         config=config,
                         tokenizer=tokenizer,
                         trust_remote_code=trust_remote_code,
                         **kwargs)
        self._config = config
        self._dtype = self._config.torch_dtype
        self._model_path = model_path
        self._tokenizer = (tokenizer if tokenizer is not None else
                           AutoTokenizer.from_pretrained(
                               model_path,
                               config=config,
                               use_fast=True,
                               trust_remote_code=trust_remote_code))
        self._processor = AutoProcessor.from_pretrained(
            model_path,
            use_fast=self.use_fast,
            trust_remote_code=trust_remote_code)
        logger.info(f"[mistral] HF processor={type(self._processor).__name__} "
                    f"tokenizer={type(self._tokenizer).__name__}")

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
    def processor(self) -> "_PixtralProcessor":
        return self._processor

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @torch.inference_mode()
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], ExtraProcessedInputs | None]:
        images = inputs.get("multi_modal_data", {}).get("image")
        do_rescale = getattr(self.processor.image_processor, "do_rescale",
                             False)
        if images is not None and isinstance(images[0], torch.Tensor):
            # The default multimodal input loader will normalize images to [0, 1] when the requested
            # format is "pt" (pytorch tensors), but not for "pil" (PIL images).
            do_rescale = False

        prompt = inputs["prompt"]
        processed = self.processor(text=prompt,
                                   images=images,
                                   do_rescale=do_rescale)
        input_ids = processed.pop("input_ids").tolist()[0]
        # Remaining in `processed`:
        # * "attention_mask": [B, num_input_tokens]
        # * "pixel_values": [B, C, H, W]
        # * "image_sizes": [B, 2]
        extra_processed_inputs = None
        pixel_values = processed.get("pixel_values")
        if pixel_values is not None:
            # We have no use for the `attention_mask`.
            processed.pop("attention_mask")
            # `image_sizes` is a `[B, 2]` tensor indicating the height and width of each image in the
            # request. If we keep it as a regular tensor, it would get converted to a CUDA tensor before
            # reaching the model forward. Since its values are used to infer the amount of padding
            # + slice the patch embeddings, this would incur a D2H copy. We therefore convert it to a
            # list here to avoid this.
            processed["image_sizes"] = processed["image_sizes"].tolist()
            # NOTE: `processed` is a dict-like object, but not actually a dict.
            extra_processed_inputs = {
                "multimodal_data": {
                    "image": {
                        **processed
                    }
                }
            }

        return input_ids, extra_processed_inputs

    def get_vocab_size(self) -> int:
        """Return the vocab size of the model."""
        # Unlike some other VLMs, mistral3's vocab size is stored in its `text_config`, not the top-level
        # config.
        return self.config.get_text_config().vocab_size

    def get_mm_token_ids(self) -> torch.Tensor:
        return torch.tensor([
            # This is the `[IMG]` token id inserted into the prompt that should be replaced with image
            # embeddings.
            self.processor.image_token_id,
            # This is the `[IMG_BREAK]` token id at the end of every "row".
            self.processor.image_break_token_id,
            # This is the `[IMG_END]` token id to signify the end of an image.
            self.processor.image_end_token_id,
        ])

    def get_mm_special_token_ids(self) -> torch.Tensor:
        return torch.tensor([
            self.processor.image_break_token_id,
            self.processor.image_end_token_id,
        ])


class MistralNativeInputProcessor(MistralPixtralEncoderContract,
                                  BaseMultimodalInputProcessor,
                                  BaseMultimodalDummyInputsBuilder):
    """Input processor for Mistral VLM checkpoints in mistral-native format.

    Unlike the HF frontend, this one serves *every* mistral-native checkpoint
    (text-only, MoE, mamba, audio and vision), which is why the inherited
    encoder contract self-gates on the presence of a vision encoder.

    The server renders a chat to token ids with mistral-common, image grids
    included (``tensorrt_llm.inputs.utils.apply_chat_template``); token ids
    with images are checked against the grids mistral-common makes of the
    images.
    """

    supports_token_id_mm_expansion = True

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: AutoTokenizer | None,
        trust_remote_code: bool = False,
        **kwargs,
    ):
        super().__init__(model_path=model_path,
                         config=config,
                         tokenizer=tokenizer,
                         trust_remote_code=trust_remote_code,
                         **kwargs)
        self._config = config
        self._dtype = self._config.torch_dtype
        self._model_path = model_path
        self._tokenizer = MistralTokenizer.from_pretrained(model_path)
        self._processor = MistralCommonImageProcessor(tokenizer=self._tokenizer,
                                                      dtype=self.dtype)
        logger.info(
            f"[mistral] native processor={type(self._processor).__name__} "
            f"tokenizer={type(self._tokenizer).__name__}")

    @property
    def config(self) -> PretrainedConfig:
        return self._config

    @property
    def tokenizer(self) -> MistralTokenizer:
        return self._tokenizer

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def processor(self) -> MistralCommonImageProcessor:
        return self._processor

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def get_vocab_size(self) -> int:
        return self.config.get_text_config().vocab_size

    def get_mm_token_ids(self) -> torch.Tensor:
        return torch.tensor([
            self.processor.image_token_id,
            self.processor.image_break_token_id,
            self.processor.image_end_token_id,
        ])

    def get_mm_special_token_ids(self) -> torch.Tensor:
        return torch.tensor([
            self.processor.image_break_token_id,
            self.processor.image_end_token_id,
        ])

    def _image_blocks(self, token_ids):
        """Locate complete native image grids, including their row delimiters."""
        blocks = []
        begin = None
        for index, token in enumerate(token_ids):
            if token == self.processor.image_token_id:
                if begin is None:
                    begin = index
            elif token == self.processor.image_end_id:
                if begin is None:
                    raise ValueError("Image end token without an image grid")
                blocks.append((begin, index + 1))
                begin = None
            elif token == self.processor.image_break_id:
                if begin is None:
                    raise ValueError(
                        "Image row delimiter without an image grid")
            elif begin is not None:
                raise ValueError("Text token inside an incomplete image grid")
        if begin is not None:
            raise ValueError("Image grid is missing its end token")
        return blocks

    @staticmethod
    def _image_payload(processed):
        processed.pop("input_ids")
        processed.pop("attention_mask", None)
        processed["image_sizes"] = processed["image_sizes"].tolist()
        return {"multimodal_data": {"image": processed}}

    def requires_input_placeholders(self, *, tokenized: bool = False) -> bool:
        """No caller-side check: this processor checks the images against the prompt.

        Text places the images at its ``[IMG]`` markers, or after itself without
        markers; token ids carry a whole image grid per image, or one ``[IMG]``
        per image that expands to its grid.
        """
        return False

    @torch.inference_mode()
    def call_with_token_ids(self, inputs, sampling_params):
        # Keep native chat/control tokens intact; decoding and re-encoding the
        # prompt would turn some control tokens into ordinary text.
        token_ids = list(inputs["prompt_token_ids"])
        images = self.processor.image_list(
            inputs.get("multi_modal_data", {}).get("image"))
        if not images:
            if self._has_vision_encoder() and not set(
                    self.get_mm_token_ids().tolist()).isdisjoint(token_ids):
                raise ValueError("Image tokens require image data")
            return token_ids, None
        processed = self.processor(text="", images=images)
        encoded = processed["input_ids"][0].tolist()
        expected = [encoded[a:b] for a, b in self._image_blocks(encoded)]
        if len(expected) != len(images):
            raise ValueError(
                "Native tokenizer image grid count does not match images")
        delimiters = (self.processor.image_break_id,
                      self.processor.image_end_id)
        if not any(token in delimiters for token in token_ids):
            # Every grid ends with [IMG_END], so ids without delimiters hold one
            # [IMG] per image, as a renderer that leaves the grids to the server
            # writes them: each expands to its image's grid.
            if token_ids.count(self.processor.image_token_id) != len(images):
                raise ValueError(
                    "Image placeholder count does not match images")
            grids = iter(expected)
            expanded = []
            for token in token_ids:
                if token == self.processor.image_token_id:
                    expanded.extend(next(grids))
                else:
                    expanded.append(token)
            return expanded, self._image_payload(processed)
        actual = [token_ids[a:b] for a, b in self._image_blocks(token_ids)]
        if actual != expected:
            raise ValueError(
                "Image token grids do not match image sizes and order")
        return token_ids, self._image_payload(processed)

    @torch.inference_mode()
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], ExtraProcessedInputs | None]:
        if inputs.get("prompt_token_ids") is not None:
            return self.call_with_token_ids(inputs, sampling_params)
        images = self.processor.image_list(
            inputs.get("multi_modal_data", {}).get("image"))
        if not images:
            return self.tokenizer.transformers_tokenizer.encode(
                inputs["prompt"]), None
        processed = self.processor(text=inputs["prompt"], images=images)
        input_ids = processed["input_ids"][0].tolist()
        return input_ids, self._image_payload(processed)


# Register the native processor's content-format metadata.  We do this
# directly rather than via @register_input_processor because that decorator
# also writes to INPUT_PROCESSOR_REGISTRY (keyed by model class), which would
# overwrite the MistralHFInputProcessor entry for Mistral3VLM.
# Mistral is the only supported case where HF preprocessor can be used with
# non-HF checkpoints, so this hack is preferred to changing the registry itself.
# mistral-common renders the chat from the messages with their image parts in
# place (OPENAI content), not from text with placeholders.
MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
    "mistral_common",
    MultimodalPlaceholderMetadata(
        placeholder_map={"image": "[IMG]"},
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.OPENAI,
    ),
    registrant_module=__name__)
MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
    "mistral_large_4",
    MultimodalPlaceholderMetadata(
        placeholder_map={"image": "[IMG]"},
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.OPENAI,
    ),
    registrant_module=__name__)
MistralNativeInputProcessor._registered_model_type = "mistral_common"


@register_auto_model("Mistral3ForConditionalGeneration")
@register_auto_model("PixtralForConditionalGeneration")
@register_input_processor(
    MistralHFInputProcessor,
    model_type="mistral3",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={"image": "[IMG]"},
        # NOTE: for mistral3 multimodal models, placeholder_placement does not strictly have to be before the text.
        # Ref: https://github.com/mistralai/mistral-common/blob/039465db2bdc0486df36365c9bdb428188482a18/
        #      src/mistral_common/tokens/tokenizers/base.py#L326
        # However, accuracy tests show that the model generates higher quality output when the image
        # precedes the text (the relative difference can be as much as ~30% for both vLLM and TRT-LLM).
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.STRING,
    ))
@register_input_processor(
    MistralHFInputProcessor,
    model_type="mistral_large_3",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        # NOTE: mistral-common uses the tokenizer to set placeholders, this will be ignored
        placeholder_map={"image": "[IMG]"},
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.STRING,
    ))
class Mistral3VLM(MultimodalModelMixin, PreTrainedModel):
    """Mistral3VLM implementation for TRTLLM.

    NOTE: for the time being, image tokens are only placed after the text (see
    `tensorrt_llm/inputs/utils.py`).
    """

    supported_encoder_attention_backends = {
        "vision": frozenset({"VANILLA", "TRTLLM", "FLASHINFER"})
    }

    supports_encoder_cache = True
    supports_mm_encoder_item_scheduling = True
    supports_mm_encoder_data_parallel = True

    def __init__(
        self,
        model_config: ModelConfig[Mistral3Config],
    ):
        # No MM E/P handoff here yet. Fail before partial model setup.
        if _is_mm_disagg():
            raise NotImplementedError(
                "Mistral3VLM does not support disaggregated inference yet. Please unset "
                f"the {_MULTIMODAL_ENV_NAME} environment variable, or set it to '0'."
            )

        config = model_config.pretrained_config
        self._supports_sdpa = True
        super().__init__(config)

        vision_feature_layer = getattr(config, "vision_feature_layer", -1)
        if vision_feature_layer != -1:
            raise ValueError(
                f"Using intermediate layers ({vision_feature_layer}) in the `PixtralVisionModel` "
                f"is not supported. Please use `vision_feature_layer=-1`.")

        self.model_dtype = getattr(config, "torch_dtype", torch.bfloat16)
        image_token_index = getattr(
            config, "image_token_index", None) or getattr(
                config.vision_config, "image_token_id", None)
        # Move with the module, but keep this derived helper out of checkpoints.
        self.register_buffer("_image_token_ids",
                             torch.tensor([image_token_index],
                                          dtype=torch.int32),
                             persistent=False)

        model_config_cp = copy.deepcopy(model_config)

        llm_model_config = self._get_sub_model_config(model_config_cp,
                                                      "text_config")
        self.model_config = model_config_cp
        llm_class = MistralForCausalLM
        if llm_model_config.pretrained_config.architectures[
                0] == "MistralLarge3ForCausalLM":
            llm_class = MistralLarge3ForCausalLM

        llm_model_config.pretrained_config.gate_cls = Mistral3Gate
        self.llm = llm_class(llm_model_config)
        self.model_config.extra_attrs.update(llm_model_config.extra_attrs)

        self._vision_tower = None
        self._multi_modal_projector = None
        if not model_config.disable_mm_encoder:
            encoder_model_config = make_multimodal_encoder_model_config(
                model_config_cp)
            # NOTE: current `modelopt` does not support quantizing the vision portion.
            # NOTE: attn_backend: Pixtral head size not always divisible by 128
            vision_model_config = self._get_sub_model_config(
                encoder_model_config,
                "vision_config",
                attn_backend=model_config.get_encoder_attention_backend(
                    "vision", "TRTLLM"),
                quant_config=None)

            self._vision_tower = modeling_pixtral.PixtralVisionModel(
                vision_model_config)
            self._multi_modal_projector = Mistral3MultiModalProjector(
                encoder_model_config).eval()
        else:
            logger.info(
                f"{type(self).__name__}: multimodal encoder disabled "
                "(disable_mm_encoder=True); serving text-only requests.")
        self._post_config()

    # This is necessary because the executor looks at
    # `model.model_config.pretrained_config.vocab_size`.
    def _post_config(self):
        self.config = self.llm.config
        self.model_config.pretrained_config = self.llm.config

    def load_weights(self, weights: Dict, weight_mapper=None, *args, **kwargs):
        vit_params_map = None
        if weight_mapper and isinstance(weight_mapper, MistralWeightMapper):
            vit_params_map = weight_mapper.pixtral_mapping

        llm_weights = filter_weights(weights=weights, prefix="language_model")
        logger.debug(f"Loading weights for {type(self.llm)}")
        if weight_mapper and type(weight_mapper) is MistralWeightMapper:
            self.llm.load_weights(llm_weights, weight_mapper=weight_mapper)
        else:
            self.llm.load_weights(llm_weights)
        logger.debug(f"Successfully loaded weights for {type(self.llm)}")

        if self._vision_tower is None:
            return

        vit_weights = filter_weights(weights=weights, prefix="vision_tower")
        logger.debug(f"Loading weights for {type(self._vision_tower)}")

        if vit_params_map is not None:
            # Pixtral uses num_attention_heads = num_key_value_heads
            self._vision_tower.config.num_key_value_heads = self._vision_tower.config.num_attention_heads
            weight_mapper.permute_qk(weights=vit_weights,
                                     config=self._vision_tower.config)
            vit_weights = weight_mapper.rename_by_params_map(
                weights=vit_weights, params_map=vit_params_map)

        self._vision_tower.load_weights(vit_weights)
        logger.debug(
            f"Successfully loaded weights for {type(self._vision_tower)}")

        logger.debug(f"Loading weights for {type(self._multi_modal_projector)}")
        mm_projector_weights = filter_weights(weights=weights,
                                              prefix="multi_modal_projector")

        if vit_params_map is not None:
            mm_projector_weights = weight_mapper.rename_by_params_map(
                weights=mm_projector_weights, params_map=vit_params_map)
        self._multi_modal_projector.load_state_dict(mm_projector_weights)
        logger.debug(
            f"Successfully loaded weights for {type(self._multi_modal_projector)}"
        )

    @property
    def lora_owner(self) -> DecoderLoraOwner:
        if not isinstance(self.llm, MistralForCausalLM):
            raise NotImplementedError(
                f"{type(self.llm).__name__} does not support decoder LoRA forwarding"
            )
        return DecoderLoraOwner(module_path="language_model")

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        return self._image_token_ids

    @property
    def embedding_dim(self) -> int:
        return self.text_embedding_layer.embedding_dim

    @property
    def embedding_dtype(self) -> torch.dtype:
        return self.text_embedding_layer.weight.dtype

    @property
    def draft_config(self):
        return self.llm.draft_config

    @property
    def draft_model(self):
        return self.llm.draft_model

    def encode_multimodal_inputs(
        self,
        multimodal_params: Sequence[MultimodalParams],
    ) -> torch.Tensor:
        if (self._vision_tower is None or self._multi_modal_projector is None):
            raise ValueError(
                "Raw multimodal inputs require a local multimodal encoder.")
        return super().encode_multimodal_inputs(multimodal_params)

    def get_language_model_extra_forward_kwargs(
        self,
        *,
        raw_input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        mm_inputs: PreparedLlmInputs,
        spec_metadata: SpecMetadata | None,
        resource_manager: Any | None = None,
        lora_params: Any | None = None,
        **forward_kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "spec_metadata": spec_metadata,
            "resource_manager": resource_manager,
            "lora_params": lora_params,
        }

    @staticmethod
    def _get_sub_model_config(
        model_config: ModelConfig[MistralConfig],
        name: str,
        **changes,
    ) -> ModelConfig:
        # Extract the subconfig from the `transformers` config and shove it into our own
        # `ModelConfig` class.
        assert name in [
            "text_config", "vision_config"
        ], f"Expected subconfig name to be either 'text_config' or 'vision_config'. Got {name} instead."
        pretrained_config = getattr(model_config.pretrained_config, name)

        sub_model_config: ModelConfig[MistralConfig] = dataclasses.replace(
            model_config,
            pretrained_config=getattr(model_config.pretrained_config, name),
            **changes,
        )
        if name == "text_config":
            sub_model_config._frozen = False
            sub_model_config.skip_create_weights_in_init = True
            if not hasattr(
                    sub_model_config.pretrained_config, "architectures"
            ) or sub_model_config.pretrained_config.architectures is None:
                sub_model_config.pretrained_config.architectures = model_config.pretrained_config.architectures
            sub_model_config._frozen = True

        # Make sure some fields that are not explicitly included in the sub config, but present
        # in the top-level config, are replicated.
        if (hasattr(sub_model_config.pretrained_config, "torch_dtype")
                and sub_model_config.pretrained_config.torch_dtype is None):
            sub_model_config.pretrained_config.torch_dtype = model_config.pretrained_config.torch_dtype or torch.bfloat16

        if name == "vision_config":
            pretrained_config = sub_model_config.pretrained_config
            defaults = {
                "head_dim": pretrained_config.hidden_size //
                pretrained_config.num_attention_heads,
                "hidden_act": "silu",
            }
            for attr, default in defaults.items():
                if not hasattr(pretrained_config, attr):
                    setattr(pretrained_config, attr, default)

        return sub_model_config

    @property
    def mm_encoder_groups(self) -> Tuple[EncoderGroup, ...]:
        return (EncoderGroup(("image", ), self._get_image_features,
                             self._build_batched_input), )

    def _build_batched_input(
            self, multimodal_params: List[MultimodalParams]
    ) -> Dict[str, torch.Tensor]:
        images = [param.multimodal_data["image"] for param in multimodal_params]
        pixel_values, image_sizes = self.batch_pixel_values(
            [image["pixel_values"] for image in images], [
                torch.as_tensor(image["image_sizes"], device="cpu")
                for image in images
            ])
        return {"pixel_values": pixel_values, "image_sizes": image_sizes}

    def get_multimodal_item_partitions(
        self,
        param: MultimodalParams,
        modality: str,
    ) -> Optional[Dict[str, MultimodalItemPartition]]:
        declared = super().get_multimodal_item_partitions(param, modality)
        if modality == "image":
            return {**_MISTRAL_IMAGE_PARTITIONS, **(declared or {})}
        return declared

    def build_multimodal_encoder_input(
        self,
        param: MultimodalParams,
        local_item_indices: Sequence[int],
        modality: Optional[str] = None,
    ) -> MultimodalParams:
        """Select images, then crop them on the host to the largest selected size.

        The processor pads all images of a request to its largest one. Without
        the crop, a small selected image would take that padding to the GPU.
        """
        selected = super().build_multimodal_encoder_input(
            param, local_item_indices, modality)
        image = selected.multimodal_data.get("image")
        if not isinstance(image, dict):
            return selected
        pixel_values = image.get("pixel_values")
        image_sizes = image.get("image_sizes")
        if (isinstance(pixel_values, torch.Tensor) and pixel_values.dim() >= 4
                and image_sizes is not None and len(image_sizes) > 0):
            # `image` is the selection's own dict; the request keeps its payload.
            height = max(int(size[0]) for size in image_sizes)
            width = max(int(size[1]) for size in image_sizes)
            image["pixel_values"] = pixel_values[..., :height, :width]
        return selected

    # Original implementation:
    # https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/mistral3/
    # modeling_mistral3.py#L341
    def _get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes: torch.Tensor,
    ):
        with nvtx_range("[mistral] ViT"):
            image_outputs = self._vision_tower(
                pixel_values=pixel_values,
                image_sizes=image_sizes,
            )

        with nvtx_range("[mistral] MM projector"):
            image_features = self._multi_modal_projector(
                image_outputs.squeeze(0), image_sizes)
        return image_features

    # Original HF implementation:
    # https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/pixtral/
    # image_processing_pixtral.py#L276
    # We switch to using torchvision's padding functionality since it supports torch tensors
    # (the transformers one expected numpy arrays).
    @staticmethod
    @torch.inference_mode()
    @nvtx_range("[mistral] Batch images")
    def batch_pixel_values(
        pixel_values: List[torch.Tensor],
        image_sizes: List[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # NOTES:
        # * `pixel_values` is a list of `[B_idx, C, H_idx, W_idx]` tensors, i.e. a batch of images as
        #   padded + batched by the input processor.
        #   The height (H_idx) and width (W_idx) of each element need not coincide.
        # * Similarly, each element in `image_sizes` describes the original image sizes prior to
        #   padding for the corresponding element in `pixel_values`.

        # The below creates a single `[sum(B_idx), 2]` tensor describing all image sizes, and then
        # calculates the maximum height / width across all of them.
        batched_image_sizes = torch.cat(image_sizes)
        max_shape = batched_image_sizes.max(dim=0).values

        # This next step then pads the pixel values potentially a second time by using the `max_shape`
        # computed above. Note that as far as this function is concerned, the original sizes for
        # batching purposes can be deduced from looking at the tensors in `pixel_values`, NOT in
        # `image_sizes`.
        pixel_values = [
            torchvision.transforms.v2.functional.pad(
                image,
                # Per torchvision docs, this should be in LTRB order if it's a sequence of 4 numbers.
                padding=[
                    0, 0, max_shape[1] - image.shape[-1],
                    max_shape[0] - image.shape[-2]
                ],
                # Values extracted from HF implementation.
                fill=0.0,
                padding_mode="constant",
            ) for image in pixel_values
        ]
        return torch.cat(pixel_values), batched_image_sizes

    @property
    def mm_token_ids(self):
        return self._image_token_ids

    def load_draft_weights(
            self,
            weights: Dict,
            weight_mapper: MistralWeightMapper | None = None) -> None:
        self.llm.load_draft_weights(weights, weight_mapper=weight_mapper)


# Original implementation:
# https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/mistral3/modeling_mistral3.py#L66
# NOTE: the main difference is the usage of TRTLLM's own `Linear` layer over pytorch's built-in layer.
class Mistral3PatchMerger(torch.nn.Module):

    def __init__(self, model_config: ModelConfig[Mistral3Config]):
        super().__init__()
        config = model_config.pretrained_config
        # Both the below are needed in order to use `_load_weights_impl`.
        self.model_config = model_config
        self.config = config

        hidden_size = config.vision_config.hidden_size
        self._spatial_merge_size = getattr(
            config, "spatial_merge_size", None) or getattr(
                config.vision_config, "spatial_merge_size")
        self._patch_size = config.vision_config.patch_size
        self.merging_layer = Linear(
            in_features=hidden_size * self._spatial_merge_size**2,
            out_features=hidden_size,
            bias=False,
            dtype=config.torch_dtype or model_config.torch_dtype,
            mapping=model_config.mapping,
        )

    @torch.inference_mode()
    def forward(self, image_features: torch.Tensor,
                image_sizes: torch.Tensor) -> torch.Tensor:
        image_sizes = [(image_size[0] // self._patch_size,
                        image_size[1] // self._patch_size)
                       for image_size in image_sizes]

        tokens_per_image = [h * w for h, w in image_sizes]
        d = image_features.shape[-1]

        permuted_tensor = []
        for image_index, image_tokens in enumerate(
                image_features.split(tokens_per_image)):
            # Reshape image_tokens into a 2D grid
            h, w = image_sizes[image_index]
            image_grid = image_tokens.view(h, w, d).permute(2, 0,
                                                            1).unsqueeze(0)
            grid = torch.nn.functional.unfold(
                image_grid,
                kernel_size=self._spatial_merge_size,
                stride=self._spatial_merge_size)
            grid = grid.view(d * self._spatial_merge_size**2, -1).t()
            permuted_tensor.append(grid)

        image_features = torch.cat(permuted_tensor, dim=0)
        image_features = self.merging_layer(image_features)
        return image_features

    def load_weights(self, weights):
        _load_weights_impl(self, weights)


# Original implementation:
# https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/mistral3/
# modeling_mistral3.py#L104C1-L127C29
class Mistral3MultiModalProjector(torch.nn.Module):

    def __init__(self, model_config: ModelConfig[Mistral3Config]):
        super().__init__()
        config = model_config.pretrained_config
        # Both the below are needed in order to use `_load_weights_impl`.
        self.model_config = model_config
        self.config = config

        dtype = config.torch_dtype or model_config.torch_dtype
        self.norm = RMSNorm(
            hidden_size=config.vision_config.hidden_size,
            # NOTE: the original implementation actually does not look at the config for this value.
            # We therefore hardcode the default value `1e-6` from `Mistral3RMSNorm`.
            eps=1e-6,
            dtype=dtype,
        )
        self.patch_merger = Mistral3PatchMerger(model_config)
        # We have hidden_size * the number of vision feature layers
        vision_feature_layer = getattr(config, "vision_feature_layer", -1)
        num_feature_layers = 1 if isinstance(vision_feature_layer,
                                             int) else len(vision_feature_layer)
        self.linear_1 = Linear(
            in_features=config.vision_config.hidden_size * num_feature_layers,
            out_features=config.text_config.hidden_size,
            bias=getattr(config, "multimodal_projector_bias", None),
            dtype=dtype,
            mapping=model_config.mapping,
        )
        self.act = ACT2FN[getattr(config, "projector_hidden_act", "gelu")]
        self.linear_2 = Linear(
            in_features=config.text_config.hidden_size,
            out_features=config.text_config.hidden_size,
            bias=getattr(config, "multimodal_projector_bias", None),
            dtype=dtype,
            mapping=model_config.mapping,
        )

    @torch.inference_mode()
    def forward(self, image_features: torch.Tensor, image_sizes: torch.Tensor):
        image_features = self.norm(image_features)
        image_features = self.patch_merger(image_features, image_sizes)
        hidden_states = self.linear_1(image_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states

    def load_weights(self, weights):
        _load_weights_impl(self, weights)
