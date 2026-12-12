# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
from typing import Any, List, Optional, Tuple, Union

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoTokenizer,
    BatchEncoding,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)
from transformers.models.auto import CONFIG_MAPPING

from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm.logger import logger

from ...inputs import (
    ContentFormat,
    ExtraProcessedInputs,
    MultimodalPlaceholderMetadata,
    MultimodalPlaceholderPlacement,
    TextPrompt,
    register_input_processor,
)
from ...inputs.tokenization import MediaTokenizer
from ...sampling_params import SamplingParams
from ..attention.backends import AttentionMetadata
from .checkpoints.hf.exaone4_5_weight_mapper import Exaone4_5HfWeightMapper
from .modeling_auto import AutoModelForCausalLM
from .modeling_multimodal_mixin import (
    _get_per_modality_tower_embeddings,
    make_multimodal_encoder_model_config,
)
from .modeling_multimodal_utils import find_input_mm_embeds, fuse_input_embeds
from .modeling_qwen2vl import (
    Qwen2_5_VisionModel,
    Qwen2VisionModelBase,
    Qwen2VLInputProcessorBase,
    Qwen2VLModelBase,
)
from .modeling_utils import ModelConfig, register_auto_model, register_vision_encoder


def _normalize_exaone4_5_mtp_layer_types(text_config: dict) -> None:
    """Remove MTP-only entries from the base decoder layer layout."""
    layer_types = text_config.get("layer_types")
    num_hidden_layers = text_config.get("num_hidden_layers")
    num_mtp_layers = text_config.get("_num_mtp_layers")
    num_nextn_predict_layers = text_config.get("num_nextn_predict_layers")

    if not (
        isinstance(layer_types, list)
        and isinstance(num_hidden_layers, int)
        and isinstance(num_mtp_layers, int)
        and num_mtp_layers > 0
        and num_mtp_layers == num_nextn_predict_layers
        and len(layer_types) == num_hidden_layers + num_mtp_layers
    ):
        return

    logger.warning(
        f"EXAONE 4.5 config includes {num_mtp_layers} trailing MTP layer type(s); "
        f"excluding them from the {num_hidden_layers}-layer base decoder layout."
    )
    text_config["layer_types"] = layer_types[:num_hidden_layers]


# transformers >= 5.8 ships native Exaone4.5 configs with the same
# sub-config-instantiation logic we'd otherwise re-implement here. Prefer
# the HF classes when available and only register local fallbacks on older
# releases (where the modules don't exist at all).
try:
    from transformers.models.exaone4_5.configuration_exaone4_5 import (
        Exaone4_5_Config as Exaone4_5Config,
    )
    from transformers.models.exaone4_5.configuration_exaone4_5 import Exaone4_5_VisionConfig
except ImportError:

    class Exaone4_5_VisionConfig(PretrainedConfig):
        model_type = "exaone4_5_vision"
        base_config_key = "vision_config"

    AutoConfig.register(Exaone4_5_VisionConfig.model_type, Exaone4_5_VisionConfig, exist_ok=True)

    class Exaone4_5Config(PretrainedConfig):
        """VLM config: nested `text_config` / `vision_config` from JSON become real sub-configs."""

        model_type = "exaone4_5"

        def __init__(
            self,
            text_config: Optional[Union[PretrainedConfig, dict]] = None,
            vision_config: Optional[Union[PretrainedConfig, dict]] = None,
            **kwargs,
        ):
            if isinstance(text_config, dict):
                text_config = copy.deepcopy(text_config)
                _normalize_exaone4_5_mtp_layer_types(text_config)
                model_type = text_config.get("model_type", "exaone4")
                # BC: EXAONE 4.5 first released with the text model type
                # as `exaone4_5_text`, later renamed to `exaone4`.
                if model_type == "exaone4_5_text":
                    model_type = "exaone4"
                text_config["model_type"] = model_type
                text_config = CONFIG_MAPPING[model_type](**text_config)
            if isinstance(vision_config, dict):
                vision_config = copy.deepcopy(vision_config)
                model_type = vision_config.get("model_type", "exaone4_5_vision")
                vision_config["model_type"] = model_type
                vision_config = CONFIG_MAPPING[model_type](**vision_config)
            super().__init__(text_config=text_config, vision_config=vision_config, **kwargs)

    AutoConfig.register(Exaone4_5Config.model_type, Exaone4_5Config, exist_ok=True)


class _ExaoneMediaTokenizer(MediaTokenizer):
    _markers = ("<|endofturn|>", "<vision>", "</vision>")
    _media_markers = _markers[1:]

    @staticmethod
    def _supports(processor: ProcessorMixin) -> bool:
        import transformers

        return (
            type(processor) is getattr(transformers, "Exaone4_5_Processor", None)
            and type(getattr(processor, "tokenizer", None)) is transformers.PreTrainedTokenizerFast
        )

    def _try_encode(self, prompt: str, kwargs: dict[str, Any]) -> BatchEncoding | None:
        if (
            len(prompt) >= self._min_chars
            and kwargs.get("padding") is True
            and isinstance(kwargs.get("padding_side"), str)
            and kwargs["padding_side"] == "right"
            and isinstance(kwargs.get("return_tensors"), str)
            and kwargs["return_tensors"] == "pt"
            and len(kwargs) == 3
        ):
            return BatchEncoding(self._encode(prompt), tensor_type="pt")
        return None


class Exaone4_5InputProcessor(Qwen2VLInputProcessorBase):
    media_tokenizer = _ExaoneMediaTokenizer

    def __init__(
        self,
        model_path: str,
        config: PretrainedConfig,
        tokenizer: AutoTokenizer,
        trust_remote_code: bool = True,
        **kwargs,
    ):
        super().__init__(
            model_path=model_path,
            config=config,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )

    def get_mrope_config(self, *args, **kwargs):
        # EXAONE4.5-VL does not consume mrope metadata, so the input processor
        # intentionally skips populating `multimodal_data['mrope_config']`.
        # Calling the base implementation would silently produce data that the
        # model never reads — fail loudly instead.
        raise NotImplementedError(
            "Exaone4_5InputProcessor does not produce mrope_config; "
            "EXAONE4.5-VL does not use M-RoPE."
        )

    def _detokenize_to_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> TextPrompt:
        media = inputs.get("multi_modal_data") or {}
        if media.get("image") or media.get("video"):
            # Media is expanded in the prompt text, and encoding the decoded
            # text again can merge tokens the caller sent apart.
            raise ValueError(
                "Cannot keep the prompt token IDs of a request with images or "
                "videos: EXAONE 4.5 expands media in the prompt text. Send the "
                "prompt as text."
            )
        return super()._detokenize_to_text_prompt(inputs, sampling_params)

    @torch.inference_mode()
    def call_with_text_prompt(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        text_prompt, mm_data, mm_processor_kwargs = (
            inputs.get("prompt"),
            inputs.get("multi_modal_data", {}),
            inputs.get("mm_processor_kwargs", {}),
        )
        # Before transformers 5.8, AutoProcessor has no EXAONE 4.5 processor
        # and returns the tokenizer, which reads no media.
        if isinstance(self.processor, PreTrainedTokenizerBase) and (
            mm_data.get("image") or mm_data.get("video")
        ):
            raise ValueError(
                "EXAONE 4.5 image and video inputs need its HF processor "
                f"(transformers >= 5.8); transformers {transformers.__version__} "
                f"loaded {type(self.processor).__name__}"
            )
        processed_inputs = self._preprocess(text_prompt, mm_data, mm_processor_kwargs)

        multimodal_data = {}
        pixel_values = processed_inputs.get("pixel_values", None)
        if pixel_values is not None:
            multimodal_data["image"] = {
                "pixel_values": pixel_values.to(self.dtype),
                "image_grid_thw": processed_inputs.get("image_grid_thw"),
            }

        pixel_values_videos = processed_inputs.get("pixel_values_videos", None)
        if pixel_values_videos is not None:
            multimodal_data["video"] = {
                "pixel_values_videos": pixel_values_videos.to(self.dtype),
                "video_grid_thw": processed_inputs.get("video_grid_thw"),
            }
        fused_input_ids = processed_inputs["input_ids"][0]
        if mm_data:
            fused_input_ids = self._postprocess(fused_input_ids)

        return fused_input_ids.to(torch.int32).tolist(), {
            "multimodal_data": multimodal_data,
        }


class Exaone4_5_VisionModel(Qwen2VisionModelBase):
    pass


@register_vision_encoder(Exaone4_5_VisionModel, vlm_base_model=Qwen2_5_VisionModel)
@register_auto_model("Exaone4_5_ForConditionalGeneration")
@register_input_processor(
    Exaone4_5InputProcessor,
    model_type="exaone4_5",
    placeholder_metadata=MultimodalPlaceholderMetadata(
        placeholder_map={
            "image": "<vision><|image_pad|></vision>",
            "video": "<vision><|video_pad|></vision>",
        },
        placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT,
        content_format=ContentFormat.STRING,
    ),
)
class Exaone4_5_ForConditionalGeneration(Qwen2VLModelBase):
    supported_encoder_attention_backends = Qwen2VLModelBase.supported_encoder_attention_backends

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        *args,
        **kwargs,
    ) -> None:
        self.original_arch = model_config.pretrained_config.architectures[0]

        config = model_config.pretrained_config

        self._supports_sdpa = True
        # Deliberately bypass `Qwen2VLModelBase.__init__` (the natural `super()`
        # call) because, unlike Qwen2/2.5-VL, EXAONE 4.5:
        #   1. uses standard llama3-style RoPE — not mrope — so we must not run
        #      the mrope-specific setup (`rope_scaling['type'] = 'mrope'`,
        #      `init_mrope_embedding`, `disable_fuse_rope` plumbing);
        #   2. ships its own causal LM (`Exaone4ForCausalLM`, read from
        #      `text_config.architectures`) and must not be forced to
        #      `["Qwen2ForCausalLM"]`;
        # We still need the `PreTrainedModel` machinery (config wiring,
        # `_supports_*` flags, weight-loading hooks), so we call it directly.
        PreTrainedModel.__init__(self, config)

        self.model_config = model_config
        self.config = model_config.pretrained_config

        if model_config.attn_backend != "TRTLLM":
            raise ValueError("Exaone4.5 only supports TRTLLM backend")

        llm_model_config = model_config.deepcopy_with_shared_extra_attrs()
        llm_model_config.pretrained_config = llm_model_config.pretrained_config.text_config
        self.llm = AutoModelForCausalLM.from_config(llm_model_config)

        if not model_config.disable_mm_encoder:
            mm_encoder_config = make_multimodal_encoder_model_config(model_config)
            self.mm_encoder = Exaone4_5_VisionModel(mm_encoder_config, Qwen2_5_VisionModel)
        else:
            self.mm_encoder = None

    def infer_max_seq_len(self) -> int:
        return self.llm.infer_max_seq_len()

    @property
    def multimodal_data_device_paths(self) -> List[str]:
        return [
            "image.pixel_values",
            "video.pixel_values_videos",
            "multimodal_embedding",
        ]

    # Its forward does not apply prompt_embeds after multimodal fusion.
    supports_prompt_embeds = False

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
        multimodal_params = kwargs.get("multimodal_params", [])
        mm_embeds = []

        mm_multimodal_params = self._get_requests_with_mm_data(multimodal_params)

        if len(mm_multimodal_params) > 0:
            if not self.model_config.disable_mm_encoder:
                mm_embeds = _get_per_modality_tower_embeddings(
                    self,
                    encoder_forward_fn=self._run_multimodal_encoder,
                    multimodal_params=mm_multimodal_params,
                )
            else:
                raise NotImplementedError(
                    "Exaone4.5-VL cannot encode media with disable_mm_encoder=True."
                )
            mm_embeds = find_input_mm_embeds(mm_embeds, mm_multimodal_params)

        input_ids, input_embeds = fuse_input_embeds(
            self.llm.model.embed_tokens,
            input_ids,
            mm_embeds,
            **kwargs,
        )

        output_prob = self.llm.forward(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=input_embeds,
            return_context_logits=return_context_logits,
        )
        return output_prob

    def load_weights(self, weights, weight_mapper: BaseWeightMapper):
        assert isinstance(weight_mapper, Exaone4_5HfWeightMapper)
        weights = weight_mapper.preprocess_weights(weights)
        if not self.model_config.disable_mm_encoder:
            self.mm_encoder.load_weights(weights)
        self.llm.load_weights(weights, weight_mapper)
