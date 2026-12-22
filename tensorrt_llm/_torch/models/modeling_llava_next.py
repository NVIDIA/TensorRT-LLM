# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
from typing import (TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Tuple,
                    Union)

import numpy as np
import torch
import torch.nn as nn
from transformers import (AutoProcessor, AutoTokenizer, LlavaNextConfig,
                          PretrainedConfig, PreTrainedModel)
from transformers.models.llava_next.modeling_llava_next import (
    LlavaNextMultiModalProjector, get_anyres_image_grid_shape,
    image_size_to_num_patches, unpad_image)

from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import \
    BaseWeightMapper
from tensorrt_llm._torch.models.checkpoints.hf.llava_next_weight_mapper import \
    LlavaNextHfWeightMapper
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalItemMetadata,
    MultimodalParams, _call_hf_processor, _tokenize_text,
    split_multimodal_embedding_items)

from ...inputs import (BaseMultimodalDummyInputsBuilder,
                       BaseMultimodalInputProcessor, ContentFormat,
                       ExtraProcessedInputs, MultimodalPlaceholderMetadata,
                       TextPrompt, TokensPrompt, register_input_processor,
                       support_multimodal_disaggregated)
from ...logger import logger
from ...sampling_params import SamplingParams
from ..attention.backends import AttentionMetadata
from ..model_config import ModelConfig
from .modeling_auto import AutoModelForCausalLM
from .modeling_clip import CLIPVisionModel
from .modeling_multimodal_utils import (find_input_mm_embeds, fuse_input_embeds,
                                        get_attached_multimodal_embeddings,
                                        get_multimodal_embeddings)
from .modeling_utils import register_auto_model, register_vision_encoder

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from transformers.models.llava_next.processing_llava_next import \
        LlavaNextProcessor

    class _LlavaNextProcessor(LlavaNextProcessor):
        tokenizer: PreTrainedTokenizerBase


class LlavaNextInputProcessor(BaseMultimodalInputProcessor,
                              BaseMultimodalDummyInputsBuilder):
    supports_token_id_mm_expansion: ClassVar[bool] = True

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
        self._tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=self.use_fast)
        self._processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=self.use_fast)
        self._model_path = model_path
        self._dtype = (self.config.text_config.torch_dtype
                       or self.config.torch_dtype)

        self.image_token_index = config.image_token_index
        self.vocab_size = config.vocab_size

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
    def processor(self) -> "_LlavaNextProcessor":
        return self._processor

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def get_mm_token_ids(self) -> Optional[torch.Tensor]:
        """Return in-vocab multimodal placeholder token IDs."""
        return torch.tensor([self.image_token_index], dtype=torch.int32)

    def get_text_with_mm_placeholders(self, mm_counts: Dict[str, int]) -> str:
        """
        Return minimal placeholder text for the given multimodal item counts,
        so that the HF processor can be called with (dummy_text, mm_data) without error.
        Used when processing tokenized prompt + MM data.

        Args:
            mm_counts (Dict[str, int]): A mapping of each multimodal modality name (e.g., 'image', 'video')
                to the count of items for that modality that need corresponding placeholders in the dummy text.

        Returns:
            str: A minimal placeholder string containing the correct number and type of multimodal placeholders,
                suitable for passing along with mm_data to the Hugging Face processor.
        """
        num_images = mm_counts.get("image", 0)
        processor = self.processor
        image_token = processor.image_token
        return image_token * num_images

    def _expand_image_placeholders_in_token_ids(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Shared logic (called by expand_prompt_token_ids_for_mm and
        build_disagg_prefill_multimodal_inputs):
        replace each image placeholder token in prompt_token_ids
        with placeholder_id repeated num_mm_tokens_per_placeholder[i] times.

        Returns:
            expanded_ids (List[int]): The new prompt token IDs with each image placeholder replaced by the correct number of MM tokens.
            mm_token_lengths (List[int]): Number of MM tokens inserted for each placeholder, in order.
            mm_token_offsets (List[int]): Offset (position) in the expanded sequence where each MM token group (for each placeholder) begins.
        """
        image_token_id = self.config.image_token_index
        # Keep the placeholder in-vocab so the model engine can locate mm
        # positions via ``torch.isin(input_ids, mm_token_ids)``. The previous
        # ``vocab_size + 1`` OOV remap is no longer needed — the model class
        # exposes ``mm_token_ids = [image_token_index]`` to the engine.
        placeholder_id = image_token_id

        expanded: List[int] = []
        mm_token_lengths: List[int] = []
        mm_token_offsets: List[int] = []
        image_idx = 0
        for tok in prompt_token_ids:
            if tok == image_token_id:
                if image_idx >= len(num_mm_tokens_per_placeholder):
                    raise ValueError(
                        "More image placeholder tokens in prompt than "
                        "num_mm_tokens_per_placeholder entries: "
                        f"found {image_idx + 1} placeholders, "
                        f"num_mm_tokens_per_placeholder has {len(num_mm_tokens_per_placeholder)} entries."
                    )
                n = num_mm_tokens_per_placeholder[image_idx]
                mm_token_offsets.append(len(expanded))
                expanded.extend([placeholder_id] * n)
                mm_token_lengths.append(n)
                image_idx += 1
            else:
                expanded.append(tok)

        if image_idx != len(num_mm_tokens_per_placeholder):
            raise ValueError(
                f"Expected {len(num_mm_tokens_per_placeholder)} image placeholders, "
                f"found {image_idx}. Ensure the prompt contains the model image "
                f"placeholder (token id {image_token_id}).")
        return expanded, mm_token_lengths, mm_token_offsets

    def expand_prompt_token_ids_for_mm(
        self,
        prompt_token_ids: List[int],
        num_mm_tokens_per_placeholder: List[int],
        hf_processor_mm_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[List[int], Optional[Dict[str, Dict[str, Any]]]]:
        """
        Expands MM placeholder tokens in `prompt_token_ids` so that each single placeholder
        is replaced by the corresponding number of multimodal feature tokens.

        This is used when processing a tokenized prompt plus multimodal data, without calling the full
        HuggingFace processor.

        Subclasses that require the HuggingFace processor or feature extractor (for example,
        to determine image-size-dependent token counts) can use `hf_processor_mm_kwargs` if provided.

        Args:
            prompt_token_ids (List[int]): The input prompt token IDs with image placeholder tokens.
            num_mm_tokens_per_placeholder (List[int]): For each MM placeholder in prompt_token_ids,
                specifies the number of MM feature tokens to expand/repeat for that placeholder.
            hf_processor_mm_kwargs (Optional[Dict[str, Any]]): Optional dictionary of arguments
                to pass to the HuggingFace processor, if needed for token expansion.

        Returns:
            Tuple[List[int], Optional[Dict[str, Dict[str, Any]]]]:
                `expanded_ids` (List[int]) — prompt token IDs with each MM placeholder expanded.
                `mm_data_updates` (Optional[Dict]) — extra fields to merge into
                `extra_processed_inputs["multimodal_data"]`. Always `None` for LLaVA-Next
                (no auxiliary streams needed).
        """
        expanded, _, _ = self._expand_image_placeholders_in_token_ids(
            prompt_token_ids, num_mm_tokens_per_placeholder)
        return expanded, None

    def _postprocess(
        self, input_ids: torch.Tensor, mm_features: Union[torch.Tensor,
                                                          List[torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Expand image placeholders and flatten the attached features.

        Args:
            input_ids: Prompt token IDs with one placeholder per image.
            mm_features: A list with one `[rows, hidden]` or
                `[frames, rows, hidden]` tensor per placeholder, or one tensor
                split into equal parts along its first dimension, one per
                placeholder. A single placeholder takes one
                `[frames, rows, hidden]` tensor.

        Returns:
            The expanded input IDs, the features as `[total_rows, hidden]`,
            and each image's row count in prompt order.
        """
        # Define model specific variables here before shared logic
        mm_tokens = torch.tensor([self.config.image_token_index
                                  ]).to(input_ids.device)
        model_hidden_size = self.config.text_config.hidden_size
        start_len = end_len = 0  # for llava, need not append start/end token around each image token
        # End model specific variables

        ## find mm token positions in input_ids
        mm_token_positions = torch.where(torch.isin(input_ids, mm_tokens))[0]
        num_medias = num_mm_tokens = len(mm_token_positions)
        if num_medias > 1 and isinstance(mm_features, torch.Tensor):
            mm_features = list(
                mm_features.split(max(1, mm_features.shape[0] // num_medias)))

        num_items = len(mm_features) if isinstance(mm_features, list) else 1
        if num_items != num_medias:
            raise ValueError(
                f"Number of image placeholders ({num_medias}) "
                f"does not match number of embeddings ({num_items})")

        if isinstance(mm_features, torch.Tensor):
            # 1 prompt + 1 media
            # "split" means what a single mm_token in the input_ids should represent
            # image: one split --> one frame
            # video: one split --> N frames
            num_frames, mm_feature_length, _ = mm_features.shape
            mm_lengths_per_split = [mm_feature_length * num_frames]
            mm_lengths_per_frame = [mm_feature_length]
            items = [mm_features]
        elif isinstance(mm_features, list):
            # 1 prompt + N media
            if {f.dim() for f in mm_features} not in ({2}, {3}):
                raise ValueError(
                    "Multimodal features must be 2-D or 3-D tensors of the same rank"
                )
            num_frames = len(mm_features) if mm_features[0].dim() == 2 else sum(
                [f.shape[0] for f in mm_features])
            mm_lengths_per_split = [
                f.shape[0] if f.dim() == 2 else f.shape[0] * f.shape[1]
                for f in mm_features
            ]
            mm_lengths_per_frame = [
                f.shape[0] if f.dim() == 2 else f.shape[1] for f in mm_features
            ]
            items = mm_features
        else:
            raise ValueError(
                f"Invalid multimodal features type: {type(mm_features)}")
        for index, item in enumerate(items):
            if item.shape[-1] != model_hidden_size:
                raise ValueError(
                    f"Multimodal embedding {index} width {item.shape[-1]} must "
                    f"match model hidden size {model_hidden_size}")
        if isinstance(mm_features, list):
            mm_features = torch.cat(mm_features, dim=0)
        mm_total_length = sum(mm_lengths_per_split)

        ## split input_ids into segments by isolating mm tokens
        mm_split_positions = torch.cat(
            [mm_token_positions, mm_token_positions + 1]).unique()
        input_ids_splits = list(input_ids.tensor_split(mm_split_positions.cpu(
        )))  # len(input_ids_splits) = num_segments after mm tokens are isolated
        # Use the in-vocab image_token_index repeated mm_total_length times
        # (instead of unique arange(vocab_size, vocab_size + L) OOV IDs).
        # ``fuse_input_embeds`` only needs a predicate that distinguishes mm vs
        # text positions, not unique per-position IDs.
        mm_ids_splits = list(
            torch.full((mm_total_length, ),
                       self.config.image_token_index,
                       dtype=input_ids.dtype,
                       device=input_ids.device).split(mm_lengths_per_split)
        )  # len(mm_ids_splits) = num_mm_segments

        for i, mm_ids in enumerate(mm_ids_splits):
            mm_ids = mm_ids.reshape(-1, mm_lengths_per_frame[i])
            mm_ids_splits[i] = mm_ids.flatten()

        ## replace mm token ids with the expanded out-of-vocab ids
        mm_split_idx = 0
        for i, split in enumerate(input_ids_splits):
            if torch.isin(split, mm_tokens).any().item():
                if mm_split_idx >= len(mm_ids_splits):
                    raise ValueError(
                        "Attached embeddings do not match the prompt")
                input_ids_splits[i] = mm_ids_splits[mm_split_idx]
                mm_split_idx += 1
        assert mm_split_idx == len(
            mm_ids_splits), "All mm_ids_splits should be consumed"

        ## concat text & mm input_ids, wrap mm feature in prompt tuning config
        fused_input_ids = torch.cat(input_ids_splits).to(
            device=input_ids.device)
        fused_length = len(input_ids) + mm_total_length + num_frames * (
            start_len + end_len) - num_medias
        assert len(
            fused_input_ids
        ) == fused_length, f"Fused input_ids length {len(fused_input_ids)} should match the sum of text and multimodal embedding lengths {fused_length}"

        # [num_frames, feature_length, hidden_dim] -> [num_frames * feature_length, hidden_dim]
        mm_features = mm_features.view(-1, mm_features.shape[-1])
        return fused_input_ids, mm_features, mm_lengths_per_split

    def build_disagg_prefill_multimodal_inputs(
        self,
        inputs: Union[TextPrompt, TokensPrompt],
        mm_handles: List[Dict[str, Any]],
        *,
        mm_hashes: list[list[int]] | None = None,
    ) -> tuple[list[int], MultimodalParams]:
        """
        Build disaggregated prefill inputs from multimodal embedding handles.

        Uses an already tokenized prompt or tokenizes the txt prompt first.

        Args:
            inputs: Inputs containing an already tokenized text prompt or a text prompt string.
            mm_handles: List of multimodal embedding handles.
            mm_hashes: Optional prompt-ordered hashes for KV-cache reuse.

        Returns:
            Expanded token IDs and common multimodal params containing
            prompt layout, item metadata, and embedding handles.
        """
        text_prompt = inputs.get("prompt")
        prompt_token_ids = inputs.get("prompt_token_ids")
        if text_prompt:
            prompt_token_ids = _tokenize_text(
                self.tokenizer, text_prompt,
                return_tensors="pt").input_ids[0].tolist()
        elif not prompt_token_ids:
            raise ValueError(
                "Text prompt or token IDs are required but neither is provided")

        if not isinstance(mm_handles, list):
            raise ValueError("mm_handles must be a list")

        expected_hidden_size = self.config.text_config.hidden_size
        for i, mm_handle in enumerate(mm_handles):
            hidden_size = mm_handle['tensor_size'][1]
            if hidden_size != expected_hidden_size:
                raise RuntimeError(
                    f"Multimodal embedding {i} hidden size {hidden_size} must match model hidden size {expected_hidden_size}"
                )

        num_mm_tokens_per_image = [h["tensor_size"][0] for h in mm_handles]
        expanded_ids, mm_token_length, mm_token_offsets = (
            self._expand_image_placeholders_in_token_ids(
                prompt_token_ids, num_mm_tokens_per_image))

        # Final assertions to check the correctness of the expanded ids.
        final_length = len(expanded_ids)
        expected_final_length = (len(prompt_token_ids) -
                                 len(num_mm_tokens_per_image) +
                                 sum(num_mm_tokens_per_image))
        assert final_length == expected_final_length, (
            f"Write position mismatch: {final_length} != {expected_final_length}"
        )
        if mm_token_length:
            assert mm_token_length[-1] + mm_token_offsets[-1] <= final_length, (
                f"mm_token_length[-1] + mm_token_offsets[-1] "
                f"({mm_token_length[-1] + mm_token_offsets[-1]}) should be less "
                f"than or equal to final_length ({final_length})")

        return expanded_ids, MultimodalParams.from_embeddings(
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
        )

    def _attach_multimodal_embeddings_impl(
        self, inputs: TextPrompt,
        multimodal_embedding: Dict[str, List[torch.Tensor]],
        sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """
        Attach pre-processed multimodal embeddings into text token stream for LlavaNext model.
        This method skips vision processing and works with externally provided embeddings.
        It replaces/expands image placeholders in the text with appropriate tokens and prepares
        the embeddings for model forward pass.
        Args:
            inputs: Text prompt containing image placeholders, or prompt_token_ids (list of int)
            multimodal_embedding: Dictionary containing pre-processed image embedding data
        Returns:
            Tuple of (token_ids, extra_processed_inputs) where:
            - token_ids: List of processed token IDs with image placeholders
            - extra_processed_inputs: Optional dictionary containing multimodal embeddings
        """
        if 'image' not in multimodal_embedding:
            raise ValueError(
                "Only image modality is supported for external multimodal embedding"
            )

        prompt_token_ids = inputs.get("prompt_token_ids")
        if prompt_token_ids is not None:
            # Token IDs already provided (e.g. tokenized+MM path): use directly, skip tokenization.
            input_ids = torch.tensor(prompt_token_ids, dtype=torch.long)
        else:
            text_prompt = inputs.get("prompt")
            if not text_prompt:
                raise ValueError(
                    "Either 'prompt' (text) or 'prompt_token_ids' is required")
            input_ids = _tokenize_text(self.tokenizer,
                                       text_prompt,
                                       return_tensors="pt").input_ids[0]

        mm_features = multimodal_embedding["image"]
        if not isinstance(mm_features, torch.Tensor):
            # Items may be dicts that also hold metadata such as
            # image_grid_thw, which LLaVA-NeXT does not use. A bare tensor is
            # left as is: _postprocess splits it across the images.
            mm_features, _ = split_multimodal_embedding_items(mm_features)
        fused_input_ids, mm_features, mm_lengths = self._postprocess(
            input_ids, mm_features)
        multimodal_data = {
            "multimodal_embedding":
            mm_features,
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY:
            MultimodalItemMetadata(
                [("image", i) for i in range(len(mm_lengths))],
                output_embedding_lengths=mm_lengths,
            ),
        }
        return fused_input_ids.to(torch.int32).tolist(), {
            "multimodal_data": multimodal_data
        }

    @torch.inference_mode()
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        text_prompt, mm_data = inputs.get("prompt"), inputs.get(
            "multi_modal_data", {})
        # Preprocess
        images = mm_data.get('image', [])
        if not images:
            processor = self.processor
            assert hasattr(processor, "tokenizer")
            return _tokenize_text(processor.tokenizer,
                                  text_prompt,
                                  return_tensors="pt").input_ids[0].to(
                                      torch.int32).tolist(), {}

        processed_values = _call_hf_processor(
            self.processor,
            dict(
                text=text_prompt,
                images=images,
                do_rescale=not (images and isinstance(images[0], torch.Tensor)),
                return_tensors="pt"))
        # Keep image_token_index in-vocab; mm positions are located by
        # the model engine via ``torch.isin(input_ids, mm_token_ids)``.
        fused_input_ids = processed_values['input_ids'][0]

        multimodal_data = {}
        multimodal_data["image"] = {
            "pixel_values": processed_values['pixel_values'],
            "image_sizes": processed_values['image_sizes'],
        }
        if len(images) > 1:
            # The HF expansion uses the original image sizes and the actual
            # processed tile dimensions for each item's feature count.
            height, width = processed_values["pixel_values"][0][0].shape[-2:]
            drop_cls = int(
                self.processor.vision_feature_select_strategy == "default")
            counts = [
                self.processor._get_number_of_features(h, w, height, width) -
                drop_cls for h, w in processed_values["image_sizes"].tolist()
            ]
            multimodal_data[
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
                    [("image", i) for i in range(len(images))],
                    output_embedding_lengths=counts)
        return fused_input_ids.to(torch.int32).tolist(), {
            "multimodal_data": multimodal_data
        }


class LlavaNextVisionModel(nn.Module):

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args,
                 **kwargs) -> None:
        super().__init__()
        self.model_config = model_config
        self.pretrained_config = model_config.pretrained_config

        clip_model_config = copy.deepcopy(self.model_config)
        clip_model_config.pretrained_config = self.model_config.pretrained_config.vision_config
        self.dtype = (
            self.model_config.pretrained_config.torch_dtype
            or self.model_config.pretrained_config.text_config.torch_dtype)
        self.vision_model = CLIPVisionModel(clip_model_config).to(self.dtype)
        self.mm_projector = LlavaNextMultiModalProjector(
            self.pretrained_config).to(self.dtype)
        self.image_newline = nn.Parameter(torch.empty(
            self.pretrained_config.text_config.hidden_size),
                                          requires_grad=False).to(self.dtype)
        self.vision_feature_select_strategy = getattr(
            self.pretrained_config, "vision_feature_select_strategy", "default")
        self.post_config()

    def load_weights(self, weights):

        def filter_weights(prefix, weights: Dict):
            result = {}
            for key, weight in weights.items():
                if key.startswith(prefix):
                    new_key = key[len(prefix):]
                    result[new_key] = weight
            return result

        visual_model_weights = filter_weights("vision_tower.", weights)
        self.vision_model.load_weights(visual_model_weights)
        mm_projector_weights = filter_weights("multi_modal_projector.", weights)
        self.mm_projector.load_state_dict(mm_projector_weights, strict=True)
        self.image_newline.data.copy_(weights["image_newline"])

    def post_config(self):
        self.config = self.pretrained_config.vision_config

    def pack_image_features(self,
                            image_features,
                            image_sizes,
                            vision_feature_select_strategy,
                            image_newline=None):
        new_image_features = []
        feature_lens = []
        for image_idx, image_feature in enumerate(image_features):
            if image_feature.shape[0] > 1:
                base_image_feature = image_feature[0]
                image_feature = image_feature[1:]
                height = width = self.config.image_size // self.config.patch_size

                num_patch_height, num_patch_width = get_anyres_image_grid_shape(
                    image_sizes[image_idx],
                    self.pretrained_config.image_grid_pinpoints,
                    self.config.image_size,
                )

                if (np.prod(image_feature.shape) %
                    (num_patch_height * num_patch_width * height * width) != 0
                        and vision_feature_select_strategy == "default"):
                    logger.warning_once(
                        "Image feature shape does not line up with the provided patch size. "
                        "You may be using the `default` vision_feature_select_strategy with a"
                        " visual encoder that does not have CLS.",
                        key="llava_next_vision_model_pack_image_features")

                image_feature = image_feature.view(num_patch_height,
                                                   num_patch_width, height,
                                                   width, -1)
                image_feature = image_feature.permute(4, 0, 2, 1,
                                                      3).contiguous()
                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                image_feature = unpad_image(image_feature,
                                            image_sizes[image_idx])
                if image_newline is not None:
                    image_feature = torch.cat(
                        (
                            image_feature,
                            image_newline[:, None, None].expand(
                                *image_feature.shape[:-1], 1).to(
                                    image_feature.device, image_feature.dtype),
                        ),
                        dim=-1,
                    )
                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                image_feature = torch.cat((base_image_feature, image_feature),
                                          dim=0)
            else:
                image_feature = image_feature[0]
                if image_newline is not None:
                    image_feature = torch.cat(
                        (image_feature, image_newline[None].to(image_feature)),
                        dim=0)
            new_image_features.append(image_feature)
            feature_lens.append(image_feature.size(0))
        feature_lens = torch.tensor(feature_lens,
                                    dtype=torch.long,
                                    device=image_features[0].device)
        return new_image_features, feature_lens

    def _pad_for_batching(
        self,
        pixel_values: list[torch.Tensor],
    ):
        """
        Pads images on the `num_of_patches` dimension with zeros to form a batch of same number of patches.

        Args:
            pixel_values (`list[torch.Tensor]`):
                A list of pixel value tensors, each of shape (`batch`, `num_patches`, `channels`, `height`, `width`)

        Returns:
            list[`torch.Tensor`]: The padded image tensors.
        """
        if not pixel_values:
            return pixel_values

        # Find max patches across all images
        max_patches = max(tensor.shape[1] for tensor in pixel_values)

        # Pad each tensor by concatenating zeros on dim=1 (num_patches)
        padded_values = []

        for pixel_value in pixel_values:
            current_patches = pixel_value.shape[1]
            if current_patches < max_patches:
                pad_len = max_patches - current_patches
                zeros = pixel_value.new_zeros(
                    (pixel_value.shape[0], pad_len, *pixel_value.shape[2:]))
                padded_pixel_value = torch.cat([pixel_value, zeros], dim=1)
            else:
                padded_pixel_value = pixel_value

            padded_values.append(padded_pixel_value)

        return padded_values

    @torch.inference_mode()
    def forward(self, multimodal_params: List[MultimodalParams]):
        pixel_values = [
            multimodal_param.multimodal_data["image"]["pixel_values"]
            for multimodal_param in multimodal_params
        ]
        image_sizes = [
            multimodal_param.multimodal_data["image"]["image_sizes"]
            for multimodal_param in multimodal_params
        ]
        pixel_values = self._pad_for_batching(pixel_values)
        pixel_values = torch.cat(pixel_values, dim=0)
        image_sizes = torch.cat(image_sizes, dim=0)

        image_num_patches = [
            image_size_to_num_patches(
                image_size=imsize,
                grid_pinpoints=self.pretrained_config.image_grid_pinpoints,
                patch_size=self.config.image_size,
            ) for imsize in image_sizes
        ]

        if pixel_values.dim() == 5:
            # stacked if input is (batch_size, num_patches, num_channels, height, width)
            _pixel_values_list = [
                pix_val[:num_patch]
                for pix_val, num_patch in zip(pixel_values, image_num_patches)
            ]
            pixel_values = torch.cat(_pixel_values_list, dim=0)

        attn_metadata = self.vision_model.prepare_attn_metadata(
            pixel_values.shape[0])
        image_features = self.vision_model(
            pixel_values,
            attn_metadata=attn_metadata,
        )
        selected_image_feature = image_features[-2][:, 1:]
        image_features = self.mm_projector(selected_image_feature)
        image_features = torch.split(image_features, image_num_patches, dim=0)

        # NOTE: 'pack_image_features' is from the HF's code
        image_features, _ = self.pack_image_features(
            image_features,
            image_sizes,
            vision_feature_select_strategy=self.vision_feature_select_strategy,
            image_newline=self.image_newline,
        )
        image_features = torch.cat(image_features, dim=0)
        return [image_features]


@support_multimodal_disaggregated
@register_vision_encoder(LlavaNextVisionModel)
@register_auto_model("LlavaNextForConditionalGeneration")
@register_input_processor(LlavaNextInputProcessor,
                          model_type="llava_next",
                          placeholder_metadata=MultimodalPlaceholderMetadata(
                              placeholder_map={"image": "<image>"},
                              content_format=ContentFormat.OPENAI,
                          ))
class LlavaNextModel(PreTrainedModel):

    # The native vision path does not apply encoder overrides.
    supported_encoder_attention_backends = {"vision": frozenset()}

    config_class = LlavaNextConfig

    def __init__(self, model_config: ModelConfig[PretrainedConfig], *args,
                 **kwargs) -> None:
        config = model_config.pretrained_config
        self._supports_sdpa = True
        super().__init__(config)
        if hasattr(self, "llm"):
            return
        if not model_config.disable_mm_encoder:
            self.mm_encoder = LlavaNextVisionModel(model_config)
        else:
            self.mm_encoder = None

        llm_model_config = copy.deepcopy(model_config)
        llm_model_config.pretrained_config = model_config.pretrained_config.text_config

        # Use the outer config's torch_dtype for the LLM, matching HF behavior
        # where `.to(outer_dtype)` overrides text sub-config dtypes. Falls back
        # to the text_config dtype if the outer config has none set.
        llm_model_config.pretrained_config.torch_dtype = (
            model_config.pretrained_config.torch_dtype
            or llm_model_config.pretrained_config.torch_dtype)

        # TODO Remove these when MistralConfig is natively supported
        llm_model_config.pretrained_config.attention_bias = False
        llm_model_config.pretrained_config.rope_scaling = None
        llm_model_config.pretrained_config.mlp_bias = False

        self.llm = AutoModelForCausalLM.from_config(llm_model_config)

        # Surface the in-vocab image placeholder to the model engine's
        # ``runners.prepare_multimodal_indices``.
        self._mm_token_ids = torch.tensor(
            [model_config.pretrained_config.image_token_index],
            dtype=torch.int32)

        self.model_config = model_config
        self.post_config()

    @property
    def mm_token_ids(self) -> torch.Tensor:
        return self._mm_token_ids

    def load_weights(self, weights, weight_mapper: BaseWeightMapper):
        if isinstance(weight_mapper, LlavaNextHfWeightMapper):
            weights = weight_mapper.preprocess_weights(weights)

        if self.mm_encoder is not None:
            self.mm_encoder.load_weights(weights)

        def filter_weights(weights: Dict):
            transformed_weights = {}
            for key, weight in weights.items():
                if key.startswith("language_model."):
                    if isinstance(weight_mapper, LlavaNextHfWeightMapper):
                        new_key = "model." + key[len("language_model."):]
                    else:
                        new_key = key[len("language_model."):]
                    transformed_weights[new_key] = weight
                elif key.startswith("lm_head."):
                    transformed_weights[key] = weight
            return transformed_weights

        language_model_weights = filter_weights(weights)
        self.llm.load_weights(language_model_weights)

    def post_config(self):
        self.config = self.llm.config
        self.model_config.pretrained_config = self.llm.config

    @property
    def vocab_size_padded(self) -> int:
        return self.llm.vocab_size_padded

    def infer_max_seq_len(self) -> int:
        return self.llm.infer_max_seq_len()

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: Optional[bool] = False,
        **kwargs,
    ) -> torch.Tensor:
        num_context_requests, num_generation_requests = attn_metadata.num_contexts, attn_metadata.num_generations
        logger.debug(f"{num_context_requests=}, {num_generation_requests=}")

        multimodal_params = kwargs.get("multimodal_params", [])
        mm_embeds = []
        if len(multimodal_params) > 0:
            if self.mm_encoder is not None:
                mm_embeds = get_multimodal_embeddings(
                    encoder_forward_fn=self.mm_encoder.forward,
                    multimodal_params=multimodal_params[:num_context_requests])
            else:
                # E/P prefill: encoder already ran; use attached embeddings.
                mm_embeds = get_attached_multimodal_embeddings(
                    multimodal_params[:num_context_requests])
            mm_embeds = find_input_mm_embeds(
                mm_embeds, multimodal_params[:num_context_requests])
        input_ids, inputs_embeds = fuse_input_embeds(
            self.llm.model.embed_tokens,
            input_ids,
            mm_embeds,
            mm_token_ids=self.mm_token_ids,
            mm_token_indices=kwargs.get("mm_token_indices"),
            text_token_indices=kwargs.get("text_token_indices"),
        )
        logits = self.llm.forward(attn_metadata, input_ids, position_ids,
                                  inputs_embeds, return_context_logits)
        return logits
