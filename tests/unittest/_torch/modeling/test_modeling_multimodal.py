# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import os
import unittest
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple, Type
from unittest.mock import Mock, call

import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner
from _torch.pyexecutor.executor_test_utils import make_partial_executor
from _torch.pyexecutor.llm_request_factory import make_llm_request
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3VLProcessor,
)
from typing_extensions import NotRequired, TypedDict
from utils.llm_data import llm_models_root

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionMetadata,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
from tensorrt_llm._torch.pyexecutor.config_utils import (
    extract_mamba_kv_cache_params,
    is_nemotron_hybrid,
    is_qwen3_hybrid,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine import multimodal
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import (
    resolve_mamba_metadata_cls,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import CppMambaHybridCacheManager
from tensorrt_llm._utils import str_dtype_to_torch
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.inputs import (
    create_input_processor,
    create_input_processor_with_hash,
    default_multimodal_input_loader,
    prompt_inputs,
)
from tensorrt_llm.inputs.multimodal import MultimodalParams, MultimodalRuntimeData
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping


def tiny_text_config() -> dict:
    """Return a fresh zero-layer decoder config for CPU constructor tests."""
    return dict(
        hidden_size=16,
        vocab_size=32,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
    )


def tiny_qwen_vision_config(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Keep the shared Qwen vision tower on CPU without its CUDA rotary table."""
    from tensorrt_llm._torch.models import modeling_qwen2vl

    monkeypatch.setattr(modeling_qwen2vl, "RotaryEmbedding", torch.nn.Identity)
    return dict(
        depth=0,
        hidden_size=16,
        num_heads=1,
        out_hidden_size=16,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        fullatt_block_indexes=[],
        window_size=8,
    )


def check_multimodal_constructor_admission(
    architecture: str, config: PretrainedConfig, *, deferred_encoder: bool = False
) -> torch.nn.Module:
    """Check both tower settings and return the worker that admits only text in a mixed batch."""
    config.architectures = [architecture]
    config.dtype = torch.bfloat16
    model_cls = get_registered_model_class(architecture)
    assert model_cls is not None

    def build_model(disable_mm_encoder: bool) -> torch.nn.Module:
        model = model_cls(
            ModelConfig(pretrained_config=deepcopy(config), disable_mm_encoder=disable_mm_encoder),
            disable_fuse_rope=True,
        )
        if deferred_encoder:
            model.load_weights({})
        return model

    model = build_model(True)
    assert model.mm_encoder is None
    assert build_model(False).mm_encoder is not None
    check_media_admission(model)
    return model


def check_media_admission(model: torch.nn.Module) -> None:
    """Check that a worker without an encoder rejects each media request and admits text."""
    image, video, text = requests = [
        make_llm_request(i, RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION, max_tokens=1)
        for i in range(3)
    ]
    image.py_multimodal_data = {"image": {"pixel_values": torch.ones(1)}}
    video.py_multimodal_data = {"video": {"pixel_values_videos": torch.ones(1)}}
    errors = Mock()
    executor = make_partial_executor(
        model_engine=SimpleNamespace(model=model),
        _fetch_new_requests=Mock(return_value=requests),
        _handle_errors=errors,
        _validate_request_budget=Mock(),
    )
    assert executor._fetch_and_activate_new_requests() == [text]
    assert errors.call_args_list == [
        call(
            f"{type(model).__name__} has no local multimodal encoder for {modality}",
            requests=[request],
            charge_budget=False,
        )
        for request, modality in ((image, "image"), (video, "video"))
    ]


class MultimodalForwardInputs(TypedDict):
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attn_metadata: AttentionMetadata
    multimodal_params: list[MultimodalParams]
    mrope_delta_read_seq_slots: NotRequired[torch.Tensor]
    mrope_delta_write_seq_slots: NotRequired[torch.Tensor]


@dataclass(repr=False)
class MultimodalScenario:
    """Configuration for a multimodal test scenario.

    Attributes:
        modality: Input type ("image", "video", "text", "multiple_image", "mixture_text_image")
        use_cuda_graph: Enable CUDA graph optimization for generation
        chunked_prefill: Process sequences in chunks to reduce memory
        kv_cache_reuse: Test KV cache reuse across iterations
    """

    modality: str = "image"
    use_cuda_graph: bool = False
    chunked_prefill: bool = False
    kv_cache_reuse: bool = False

    def __post_init__(self):
        """Validate scenario configuration."""
        valid_modalities = [
            "image",
            "video",
            "text",
            "multiple_image",
            "mixture_text_image",
        ]
        if self.modality not in valid_modalities:
            raise ValueError(
                f"Invalid modality '{self.modality}'. "
                f"Valid modalities: {', '.join(valid_modalities)}"
            )

    def __repr__(self) -> str:
        """Return string representation of the scenario."""
        features = []
        features.append(f"modality:{self.modality.lower()}")
        if self.use_cuda_graph:
            features.append("cuda_graph")
        if self.chunked_prefill:
            features.append("chunked_prefill")
        if self.kv_cache_reuse:
            features.append("kv_cache_reuse")
        return "-".join(features)


class TestModelingMultimodal(unittest.TestCase, ABC):
    cuda_graph_use_mrope = False
    # Prompt tokens that the video scenario's KV cache and attention metadata hold.
    video_token_budget = 16384
    # The TRT-LLM processor keeps the loader's video frames and their source times.
    # The HF reference then receives the same frames and metadata without sampling again.
    hf_video_keeps_loader_frames = False

    @abstractmethod
    def get_model_config(self) -> Dict:
        """Return the model configuration dictionary."""

    @abstractmethod
    def get_trtllm_model_class(self) -> Type:
        """Return the TensorRT-LLM model class."""

    @abstractmethod
    def get_hf_model_class(self) -> Type:
        """Return the HuggingFace model class."""

    @abstractmethod
    def get_weight_mapper_class(self) -> Type:
        """Return the weight mapper class."""

    @abstractmethod
    def get_model_type(self) -> str:
        """Return the model type string."""

    @abstractmethod
    def get_model_config_class(self) -> Type:
        """Return the model configuration class."""

    @property
    def trust_remote_code(self) -> bool:
        """Return whether to trust remote code. Will override when using custom config and model classes."""
        return False

    @property
    def skip_hf_inference(self) -> bool:
        """Return whether to skip HuggingFace inference."""
        # There are some cases which we want to skip HF inference:
        # 1. The transformer version required by HF inference is not compatible with the one used in TRTLLM.
        # 2. We need to add more codes to support features required by the HF model.
        return False

    def get_dtype(self) -> torch.dtype:
        """Return the model data type (default: from config's torch_dtype field)."""
        config = self.get_model_config()
        dtype_str = config.get("torch_dtype", "bfloat16")

        if isinstance(dtype_str, torch.dtype):
            return dtype_str
        return str_dtype_to_torch(dtype_str)

    def get_raw_test_inputs(self, modality: str) -> Tuple[List[str], List[str]]:
        """Get test inputs (prompts, media_paths) for a given modality.

        Override to provide custom test inputs. Default test data location:
        {LLM_MODELS_ROOT}/multimodals/test_data/
        """
        test_data_root = Path(os.path.join(llm_models_root(), "multimodals", "test_data"))

        if modality == "image":
            prompts = ["Describe the natural environment in the image."]
            media = [str(test_data_root / "seashore.png")]
        elif modality == "multiple_image":
            prompts = ["Describe the difference between the two images."]
            media = [str(test_data_root / "inpaint.png"), str(test_data_root / "61.jpg")]
        elif modality == "video":
            prompts = ["Tell me what you see in the video briefly."]
            media = [str(test_data_root / "OAI-sora-tokyo-walk.mp4")]
        elif modality == "mixture_text_image":
            prompts = ["Describe the scene in the image briefly.", "Who invented the internet?"]
            media = [[str(test_data_root / "inpaint.png")], []]
        elif modality == "text":
            prompts = ["Who invented the internet?"]
            media = []
        else:
            raise ValueError(
                f"Invalid modality: {modality}. "
                f"Supported modalities: image, multiple_image, video, mixture_text_image, text"
            )

        return prompts, media

    def create_hf_config(self) -> PretrainedConfig:
        config_dict = deepcopy(self.get_model_config())
        config_class = self.get_model_config_class()
        hf_config = config_class.from_dict(config_dict)
        return hf_config

    def get_trtllm_pretrained_config(self) -> PretrainedConfig:
        """Return the pretrained config used to construct the TRT-LLM model."""
        return self.hf_config

    def create_trtllm_model(
        self, load_weights: bool = False, hf_model_state_dict: Optional[Dict] = None, **kwargs
    ) -> Tuple[PreTrainedModel, ModelConfig]:
        """Create a TensorRT-LLM model instance."""

        pretrained_config = self.get_trtllm_pretrained_config()
        model_config = ModelConfig(pretrained_config=pretrained_config)
        model_config.max_num_tokens = max(
            self.get_max_num_tokens(scenario) for scenario in self.get_scenarios()
        )
        model_class = self.get_trtllm_model_class()
        model = model_class(model_config, **kwargs).to("cuda")
        slots = max(self.get_kv_cache_config(s)["batch_size"] for s in self.get_scenarios())
        multimodal.maybe_bind_mrope_delta_cache(model, slots)

        if load_weights:
            weight_mapper_class = self.get_weight_mapper_class()
            if weight_mapper_class is not None:
                weight_mapper = weight_mapper_class()
                weight_mapper.init_model_and_config(model, pretrained_config)
                model.load_weights(hf_model_state_dict, weight_mapper)
            else:
                model.load_weights(hf_model_state_dict)

            for module in model.modules():
                if hasattr(module, "post_load_weights") and not getattr(
                    module, "_weights_removed", False
                ):
                    module.post_load_weights()

        # ModelEngine builds the vision encoders' AttentionMetadata after
        # load via `setup_mm_encoder_attn_metadata`. These standalone
        # model tests don't go through the engine, so mirror that walk here --
        # otherwise the encoder forward raises on an uninitialized attn_metadata.
        for module in model.modules():
            if isinstance(module, MultimodalEncoderMixin):
                module.setup_attn_metadata(
                    max_num_tokens=model_config.max_num_tokens,
                )

        return model, model_config

    def create_hf_model(self, pretrained_config: PretrainedConfig) -> PreTrainedModel:
        """Create a HuggingFace model instance."""
        hf_model_class = self.get_hf_model_class()
        hf_model = hf_model_class(pretrained_config).to(self.device).to(self.get_dtype())
        hf_model.eval()

        return hf_model

    def get_tolerance(self) -> Tuple[float, float]:
        """Get tolerance values (atol, rtol) for output comparison."""
        return 0.4, 0.4

    def compare_outputs(
        self,
        trtllm_output: torch.Tensor,
        hf_output: torch.Tensor,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
    ) -> bool:
        """Compare TensorRT-LLM and HuggingFace outputs within tolerance."""
        if atol is None or rtol is None:
            default_atol, default_rtol = self.get_tolerance()
            atol = atol if atol is not None else default_atol
            rtol = rtol if rtol is not None else default_rtol

        try:
            torch.testing.assert_close(trtllm_output, hf_output, atol=atol, rtol=rtol)
            return True
        except AssertionError:
            max_diff = torch.max(torch.abs(trtllm_output - hf_output)).item()
            mean_diff = torch.mean(torch.abs(trtllm_output - hf_output)).item()
            print("Output comparison failed:")
            print(f"  Max absolute difference: {max_diff}")
            print(f"  Mean absolute difference: {mean_diff}")
            print(f"  Tolerance: atol={atol}, rtol={rtol}")
            raise

    def get_kv_cache_config(self, scenario: MultimodalScenario) -> Dict:
        """Get KV cache configuration (tokens_per_block, max_seq_len, batch_size)."""
        tokens_per_block = 128
        batch_size = 16

        if scenario.modality == "video":
            max_seq_len = self.video_token_budget
        else:
            max_seq_len = 8192

        return {
            "tokens_per_block": tokens_per_block,
            "max_seq_len": max_seq_len,
            "batch_size": batch_size,
        }

    def get_kv_cache_manager(
        self,
        dtype: torch.dtype,
        config: PretrainedConfig,
        tokens_per_block: int,
        max_seq_len: int,
        batch_size: int,
        num_blocks: int,
    ):
        """Get KV cache manager for testing."""
        dtype_map = {
            torch.half: tensorrt_llm.bindings.DataType.HALF,
            torch.float16: tensorrt_llm.bindings.DataType.HALF,
            torch.bfloat16: tensorrt_llm.bindings.DataType.BF16,
        }

        if dtype not in dtype_map:
            raise ValueError(
                f"Unsupported dtype: {dtype}. Supported dtypes: {list(dtype_map.keys())}"
            )

        kv_cache_dtype = dtype_map[dtype]
        mapping = Mapping(world_size=1, tp_size=1, rank=0)
        kv_cache_config = KvCacheConfig(max_tokens=num_blocks * tokens_per_block)

        # VL configs (e.g. Qwen3VLConfig) in transformers 5.x no longer
        # proxy text_config attributes to the outer config level.
        text_config = getattr(config, "text_config", config)
        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=text_config.num_hidden_layers,
            num_kv_heads=text_config.num_key_value_heads,
            head_dim=getattr(text_config, "head_dim", None)
            or text_config.hidden_size // text_config.num_attention_heads,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )
        return kv_cache_manager

    def get_input_processor(self, model_path: str):
        """Get input processor for the model."""
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        input_processor = create_input_processor(model_path, tokenizer=tokenizer)
        return input_processor

    def get_raw_trtllm_inputs(self, modality: str, prompt: List[str], media: List[str]):
        """Get inputs formatted for TensorRT-LLM model."""
        model_path = getattr(
            self.hf_model.config,
            "_name_or_path",
            getattr(self.hf_model, "model_config", {})
            .get("pretrained_config", {})
            .get("_name_or_path", ""),
        )
        processor = self.get_input_processor(model_path)
        inputs = default_multimodal_input_loader(
            tokenizer=processor.tokenizer,
            model_dir=model_path,
            model_type=self.get_model_type(),
            modality=modality,
            prompts=prompt,
            media=media,
            image_data_format="pt",
            num_frames=8,
            device="cpu",
        )
        inputs = [prompt_inputs(i) for i in inputs]

        input_ids = []
        multimodal_params_list = []
        for input in inputs:
            input_processor_with_hash = create_input_processor_with_hash(processor)
            prompt_token_ids, extra_processed_inputs = input_processor_with_hash(input, None)
            input_ids.extend(prompt_token_ids)
            multimodal_params = MultimodalParams(
                multimodal_data=extra_processed_inputs.get("multimodal_data"),
                multimodal_input=extra_processed_inputs.get("multimodal_input"),
            )
            multimodal_params.to_device(
                "multimodal_data",
                self.device,
                pin_memory=True,
                target_keywords=getattr(self.trtllm_model, "multimodal_data_device_paths", None),
            )
            multimodal_params_list.append(multimodal_params)
        input_ids = torch.tensor(input_ids, dtype=torch.int32, device=self.device)
        return input_ids, multimodal_params_list

    def get_trtllm_inputs(
        self,
        input_ids: torch.Tensor,
        multimodal_params_list: list[MultimodalParams],
        is_gen: bool = False,
        num_cached_tokens_per_seq: int | list[int] | None = None,
        total_prompt_len: int | None = None,
    ) -> MultimodalForwardInputs:
        """Prepare inputs for TensorRT-LLM model forward pass.

        `total_prompt_len`: full request prompt length. Required for chunked
        prefill so `embed_mask_cumsum` is sized to the whole request (matches
        production's request-invariant cumsum from
        `tensorrt_llm.inputs.registry.maybe_compute_mm_embed_cumsum`). Defaults
        to `num_cached + input_ids.size(-1)` for non-chunked callers.
        """
        if self.attn_metadata is None:
            raise ValueError("attn_metadata must be initialized before calling get_trtllm_inputs")

        request_ids = [1]
        if isinstance(num_cached_tokens_per_seq, int):
            num_cached_tokens_per_seq = [num_cached_tokens_per_seq]
        prompt_lens = [input_ids.size(-1)]
        if is_gen:
            gen_input_ids = torch.tensor([900], dtype=torch.int, device="cuda")
            num_cached_tokens_per_seq = [input_ids.size(-1)]
            seq_lens = torch.tensor([gen_input_ids.size(-1)], dtype=torch.int, pin_memory=True)
            num_contexts = 0
            position_ids = [
                torch.arange(
                    input_ids.size(-1),
                    input_ids.size(-1) + gen_input_ids.size(-1),
                    dtype=torch.int32,
                )
            ]
            multimodal_params_list = []
            input_ids = gen_input_ids
        else:
            num_cached_tokens_per_seq = num_cached_tokens_per_seq or [0]
            seq_lens = torch.tensor([input_ids.size(-1)], dtype=torch.int, pin_memory=True)
            num_contexts = 1
            position_ids = [torch.arange(0, input_ids.size(-1), dtype=torch.int32)]
            if (mi := multimodal_params_list[0].multimodal_input) is not None:
                prompt_len = (
                    total_prompt_len
                    if total_prompt_len is not None
                    else num_cached_tokens_per_seq[0] + input_ids.size(-1)
                )
                full_mask = torch.zeros(prompt_len, dtype=torch.bool)
                for unit_idx in range(len(mi.multimodal_positions)):
                    pos = mi.multimodal_positions[unit_idx]
                    length = mi.multimodal_lengths[unit_idx]
                    # Default all positions inside the outer box to embed=True
                    # (tests here don't model inline specials).
                    full_mask[pos : pos + length] = True
                multimodal_runtime = MultimodalRuntimeData(
                    embed_mask_cumsum=full_mask.cumsum(0, dtype=torch.int64),
                    past_seen_token_num=num_cached_tokens_per_seq[0],
                    chunk_end_pos=(num_cached_tokens_per_seq[0] + input_ids.size(-1)),
                )
            else:
                multimodal_runtime = None
            multimodal_params_list[0].multimodal_runtime = multimodal_runtime

        self.attn_metadata.seq_lens = seq_lens
        self.attn_metadata.beam_width = 1
        self.attn_metadata.request_ids = request_ids
        self.attn_metadata.prompt_lens = prompt_lens
        self.attn_metadata.num_contexts = num_contexts
        self.attn_metadata.num_chunked_ctx_requests = 0
        self.attn_metadata.kv_cache_params = KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=num_cached_tokens_per_seq,
        )
        position_ids = torch.cat(position_ids).unsqueeze(0).cuda()

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "attn_metadata": self.attn_metadata,
            "multimodal_params": multimodal_params_list,
        }

    def get_hf_inputs(self, modality: str, prompt: List[str], media: List[str]):
        """Get inputs formatted for HuggingFace model."""
        model_path = getattr(
            self.hf_model.config,
            "_name_or_path",
            getattr(self.hf_model, "model_config", {})
            .get("pretrained_config", {})
            .get("_name_or_path", ""),
        )
        hf_processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        inputs = default_multimodal_input_loader(
            tokenizer=hf_processor.tokenizer,
            model_dir=model_path,
            model_type=self.get_model_type(),
            modality=modality,
            prompts=prompt,
            media=media,
            image_data_format="pt",
            num_frames=8,
            device="cpu",
        )
        inputs = [prompt_inputs(i) for i in inputs]

        images = []
        videos = None
        video_kwargs = {}

        if modality in ["image", "multiple_image"]:
            images = [input["multi_modal_data"]["image"] for input in inputs]
        elif modality == "mixture_text_image":
            for input in inputs:
                if input.get("multi_modal_data", {}).get("image", None) is not None:
                    images.append(input["multi_modal_data"]["image"])
        elif modality == "video":
            images = None
            videos = [input["multi_modal_data"][f"{modality}"][0].frames for input in inputs]
            if self.hf_video_keeps_loader_frames:
                video_kwargs = {
                    "video_metadata": [
                        input["multi_modal_data"][modality][0].metadata for input in inputs
                    ],
                    "do_sample_frames": False,
                }
        elif modality == "text":
            # For text-only modality, no images or videos needed
            pass
        else:
            raise ValueError(f"Invalid modality: {modality}")
        # transformers 5.x's ``ProcessorMixin._merge_kwargs`` strictly
        # validates per-modality kwargs against a TypedDict, and some
        # Qwen3-VL checkpoints leak processor *output* keys (e.g.
        # ``video_grid_thw``) into ``output_kwargs[<modality>]`` via the
        # tokenizer's ``init_kwargs`` / ``model_input_names``, tripping
        # validation. The Qwen3-VL input processor's ``__init__`` installs a
        # process-wide filter that drops those keys before the validator sees
        # them.
        texts = [input["prompt"] for input in inputs]
        if modality == "video" and isinstance(hf_processor, Qwen3VLProcessor):
            # Transformers 5.15.1 Qwen3VLProcessor emits per-frame vision markers
            # around `<|video_pad|>`; strip outer framing from TRT-LLM's placeholder
            # prompt so the HF reference sees the same token sequence as
            # Qwen3VLInputProcessorBase._preprocess.
            framed_video = "<|vision_start|><|video_pad|><|vision_end|>"
            texts = [text.replace(framed_video, "<|video_pad|>", 1) for text in texts]
        processor_inputs = hf_processor(
            text=texts,
            images=images,
            videos=videos,
            padding=True,
            return_tensors="pt",
            do_rescale=False,
            **video_kwargs,
        ).to(self.device)
        # Transformers 5.5.x's `compute_3d_position_ids` raises a ValueError when
        # multimodal grids are passed without `mm_token_type_ids`. The processor
        # already returns this tensor for both image and video modalities, so
        # keep it in the inputs to satisfy the new HF reference path.
        return processor_inputs

    def run_trtllm_forward(
        self, trtllm_inputs: MultimodalForwardInputs, use_cuda_graph: bool = False
    ) -> torch.Tensor:
        """Run forward pass on TensorRT-LLM model."""
        if not use_cuda_graph:
            trtllm_inputs["attn_metadata"].prepare()
            return self.trtllm_model.forward(**trtllm_inputs)
        else:
            graph_runner = create_mock_cuda_graph_runner(1, use_mrope=self.cuda_graph_use_mrope)
            trtllm_inputs["attn_metadata"] = trtllm_inputs[
                "attn_metadata"
            ].create_cuda_graph_metadata(1)

            # Prepare metadata before capture
            trtllm_inputs["attn_metadata"].prepare()

            key = KeyType(batch_size=1, draft_len=0)
            graph_runner.capture(
                key=key,
                forward_fn=lambda inputs: self.trtllm_model.forward(**inputs),
                initial_inputs=trtllm_inputs,
            )
            for _ in range(2):
                # Run it twice. This helps us catch problems if buffers are accidentally reallocated in prepare().
                trtllm_inputs["attn_metadata"].prepare()
                logits = graph_runner.replay(key=key, current_inputs=trtllm_inputs)
            return logits.clone()

    def init_kv_cache_manager(self, scenario: MultimodalScenario):
        """Initialize KV cache manager for a test scenario.

        Args:
            scenario: Test scenario configuration

        Note:
            This method uses get_kv_cache_config() to obtain configuration.
            Override get_kv_cache_config() to customize cache settings.

            For hybrid linear-attention models (Qwen3Next, Qwen3.5,
            Nemotron-Hybrid) this dispatches to
            `get_hybrid_kv_cache_manager` so the linear-attention layers
            get a `CppMambaHybridCacheManager` for SSM/conv state.
            Mirrors the production dispatch in
            `_util.py:_create_kv_cache_manager`.
        """
        # Get cache configuration from the configurable method
        cache_config = self.get_kv_cache_config(scenario)
        tokens_per_block = cache_config["tokens_per_block"]
        max_seq_len = cache_config["max_seq_len"]
        batch_size = cache_config["batch_size"]

        num_blocks = (max_seq_len + tokens_per_block - 1) // tokens_per_block

        config = self.model_config.pretrained_config
        text_config = getattr(config, "text_config", config)

        if is_qwen3_hybrid(text_config) or is_nemotron_hybrid(text_config):
            self.kv_cache_manager = self.get_hybrid_kv_cache_manager(
                text_config=text_config,
                tokens_per_block=tokens_per_block,
                max_seq_len=max_seq_len,
                batch_size=batch_size,
                num_blocks=num_blocks,
            )
        else:
            self.kv_cache_manager = self.get_kv_cache_manager(
                dtype=self.model_config.pretrained_config.torch_dtype,
                config=self.model_config.pretrained_config,
                tokens_per_block=tokens_per_block,
                max_seq_len=max_seq_len,
                batch_size=batch_size,
                num_blocks=num_blocks,
            )

        self.kv_cache_manager.add_dummy_requests(
            request_ids=[1],
            token_nums=[max_seq_len],
            **self._dummy_request_kwargs(scenario),
        )

    def _dummy_request_kwargs(self, scenario: MultimodalScenario) -> Dict:
        """Optional override hook for extra kwargs to `add_dummy_requests`.

        Subclasses for mRoPE-using models (Qwen3-VL, Qwen3.5-VL, …) should
        return `{"use_mrope": True}` here so the cache manager allocates the
        mRoPE position-id buffer at dummy-request time.
        Defaults to an empty dict, preserving existing behavior for tests
        that don't care.
        """
        return {}

    def get_hybrid_kv_cache_manager(
        self,
        text_config: PretrainedConfig,
        tokens_per_block: int,
        max_seq_len: int,
        batch_size: int,
        num_blocks: int,
    ):
        """Build a `CppMambaHybridCacheManager` for hybrid linear-attention
        models (Qwen3Next, Qwen3.5, Nemotron-Hybrid).

        Mirrors the production construction in
        `_util.py:_create_kv_cache_manager` for `is_qwen3_hybrid` /
        `is_nemotron_hybrid` configs: pulls the state-shape / dtype /
        layer-mask parameters from `extract_mamba_kv_cache_params` and
        threads them through the constructor. Tests that need a different
        concrete manager (e.g. `MixedMambaHybridCacheManager` for
        disagg-style coverage) should override this method.
        """
        dtype_map = {
            torch.half: tensorrt_llm.bindings.DataType.HALF,
            torch.float16: tensorrt_llm.bindings.DataType.HALF,
            torch.bfloat16: tensorrt_llm.bindings.DataType.BF16,
        }

        mamba_params = extract_mamba_kv_cache_params(text_config)
        mamba_layer_mask, full_attention_layer_mask = mamba_params.get_layer_masks()
        if mamba_params.dtype not in dtype_map:
            raise ValueError(
                f"Unsupported dtype for hybrid cache manager: "
                f"{mamba_params.dtype}. Supported: {list(dtype_map.keys())}"
            )
        kv_cache_dtype = dtype_map[mamba_params.dtype]

        head_dim = getattr(text_config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = text_config.hidden_size // text_config.num_attention_heads

        # Hybrid managers read Pydantic-only Mamba fields from KvCacheConfig.
        kv_cache_config = KvCacheConfig(max_tokens=num_blocks * tokens_per_block)
        mapping = Mapping(world_size=1, tp_size=1, rank=0)

        return CppMambaHybridCacheManager(
            # mamba cache parameters (positional)
            mamba_params.state_size,
            mamba_params.conv_kernel,
            mamba_params.num_heads,
            mamba_params.n_groups,
            mamba_params.head_dim,
            mamba_params.num_mamba_layers,
            mamba_layer_mask,
            mamba_params.dtype,
            mamba_params.mamba_ssm_cache_dtype,
            # kv cache parameters (positional)
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            # kw-only
            num_layers=sum(full_attention_layer_mask),
            layer_mask=full_attention_layer_mask,
            num_kv_heads=text_config.num_key_value_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )

    def get_max_num_tokens(self, scenario: MultimodalScenario) -> int:
        """Get maximum number of tokens for attention metadata."""
        if scenario.chunked_prefill:
            return 128
        elif scenario.modality == "video":
            return self.video_token_budget
        else:
            return 8192

    def init_attn_metadata(self, scenario: MultimodalScenario):
        """Initialize attention metadata for a test scenario."""
        metadata_cls = get_attention_backend(self.model_config.attn_backend).Metadata
        max_num_tokens = self.get_max_num_tokens(scenario)

        self.attn_metadata = metadata_cls(
            max_num_requests=16,
            max_num_sequences=1,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=self.kv_cache_manager,
            runtime_features=self.runtime_features,
        )
        self.attn_metadata.mamba_metadata_cls = resolve_mamba_metadata_cls(
            self.trtllm_model, self.kv_cache_manager
        )

    def run_scenario_test(self, scenario: MultimodalScenario) -> bool:
        """Run a complete test scenario including context and generation phases."""
        prompts, media = self.get_raw_test_inputs(scenario.modality)
        trtllm_input_ids, multimodal_params_list = self.get_raw_trtllm_inputs(
            scenario.modality, prompts, media
        )

        result = True

        # Context Phase
        print("  Running context phase...")
        with torch.inference_mode():
            logits = None
            if scenario.chunked_prefill:
                chunk_size = 128
                total_prompt_len = len(trtllm_input_ids)
                for i in range(0, len(trtllm_input_ids), chunk_size):
                    ctx_trtllm_inputs = self.get_trtllm_inputs(
                        trtllm_input_ids[i : i + chunk_size],
                        multimodal_params_list,
                        is_gen=False,
                        num_cached_tokens_per_seq=[i],
                        total_prompt_len=total_prompt_len,
                    )
                    logits = self.run_trtllm_forward(ctx_trtllm_inputs, use_cuda_graph=False)

            elif scenario.kv_cache_reuse:
                # KV cache reuse: run twice with different cache states
                first = True
                for iteration in range(2):
                    num_cached_tokens_per_seq = 0 if first else [trtllm_input_ids.size(-1) - 1]
                    current_trtllm_input_ids = trtllm_input_ids if first else trtllm_input_ids[-1:]
                    ctx_trtllm_inputs = self.get_trtllm_inputs(
                        current_trtllm_input_ids,
                        multimodal_params_list,
                        is_gen=False,
                        num_cached_tokens_per_seq=num_cached_tokens_per_seq,
                    )
                    logits = self.run_trtllm_forward(ctx_trtllm_inputs, use_cuda_graph=False)
                    first = False

            else:
                # Standard context processing
                ctx_trtllm_inputs = self.get_trtllm_inputs(
                    trtllm_input_ids, multimodal_params_list, is_gen=False
                )
                logits = self.run_trtllm_forward(ctx_trtllm_inputs, use_cuda_graph=False)

            # Compare context outputs
            hf_inputs = self.get_hf_inputs(scenario.modality, prompts, media)
            if self.skip_hf_inference:
                ref = None
            else:
                ref = self.hf_model.forward(**hf_inputs, use_cache=True)

            if not self.skip_hf_inference:
                try:
                    self.compare_outputs(logits, ref.logits[:, -1].float())
                    print("  ✓ Context phase passed")
                except AssertionError:
                    print("  ✗ Context phase failed")
                    result = False
            else:
                print("  ✓ Context phase passed (skipped HF inference)")

        # Generation Phase
        print("  Running generation phase...")
        gen_trtllm_inputs = self.get_trtllm_inputs(
            trtllm_input_ids, multimodal_params_list, is_gen=True
        )
        past_key_values = ref.past_key_values if not self.skip_hf_inference else None
        gen_hf_inputs = {
            "input_ids": gen_trtllm_inputs["input_ids"].unsqueeze(0),
            "position_ids": gen_trtllm_inputs["position_ids"],
            "past_key_values": past_key_values,
            "use_cache": True,
        }

        with torch.inference_mode():
            logits = self.run_trtllm_forward(gen_trtllm_inputs, scenario.use_cuda_graph)
            if self.skip_hf_inference:
                ref = None
            else:
                ref = self.hf_model.forward(**gen_hf_inputs)
            if not self.skip_hf_inference:
                try:
                    self.compare_outputs(logits, ref.logits[:, -1].float())
                    print("  ✓ Generation phase passed")
                except AssertionError:
                    print("  ✗ Generation phase failed")
                    result = False
            else:
                print("  ✓ Generation phase passed (skipped HF inference)")
        self.kv_cache_manager.shutdown()
        self.attn_metadata = None

        return result

    def get_scenarios(self) -> List[MultimodalScenario]:
        """Get all scenarios to test. Override to customize test scenarios."""
        scenarios = [
            # ==== Modality Sanity Checks ====
            MultimodalScenario(
                modality="image", use_cuda_graph=False, chunked_prefill=False, kv_cache_reuse=False
            ),
            MultimodalScenario(
                modality="video", use_cuda_graph=False, chunked_prefill=False, kv_cache_reuse=False
            ),
            MultimodalScenario(
                modality="multiple_image",
                use_cuda_graph=False,
                chunked_prefill=False,
                kv_cache_reuse=False,
            ),
            # ==== CUDA Graph Scenarios ====
            MultimodalScenario(
                modality="image", use_cuda_graph=True, chunked_prefill=False, kv_cache_reuse=False
            ),
            # ==== Chunked Prefill Scenarios ====
            MultimodalScenario(
                modality="image", use_cuda_graph=False, chunked_prefill=True, kv_cache_reuse=False
            ),
            # ==== KV Cache Reuse Scenarios ====
            MultimodalScenario(
                modality="image", use_cuda_graph=False, chunked_prefill=False, kv_cache_reuse=True
            ),
        ]
        return scenarios

    def setUp(self):
        """Initialize models and configurations for testing."""
        torch.random.manual_seed(0)

        # TODO: Add multi-GPU support
        self.device = torch.device("cuda:0")

        # Pre-initialize fields that tearDown / setup_scenario expect to
        # exist. Without this, a test method that doesn't run
        # setup_scenario (e.g. a setUp-only smoke test) leaves
        # self.kv_cache_manager unset and tearDown errors with
        # AttributeError on the ``is not None`` check.
        self.kv_cache_manager = None
        self.attn_metadata = None

        self.hf_config = self.create_hf_config()
        if self.skip_hf_inference:
            # Create a dummy torch module if skipping HF inference.
            # `hf_config` is saved into the module and will be used later.
            self.hf_model = torch.nn.Module()
            self.hf_model.config = self.hf_config
            self.trtllm_model, self.model_config = self.create_trtllm_model(
                load_weights=False, hf_model_state_dict=self.hf_model.state_dict()
            )
        else:
            self.hf_model = self.create_hf_model(self.hf_config)
            self.trtllm_model, self.model_config = self.create_trtllm_model(
                load_weights=True, hf_model_state_dict=self.hf_model.state_dict()
            )
        self.runtime_features = AttentionRuntimeFeatures()

    def tearDown(self):
        """Cleanup resources and free GPU memory."""
        if self.kv_cache_manager is not None:
            try:
                self.kv_cache_manager.shutdown()
            except Exception as e:
                print(f"Warning: Error during KV cache manager shutdown: {e}")
            self.kv_cache_manager = None

        self.attn_metadata = None
        self.runtime_features = None
        self.hf_model = None
        self.trtllm_model = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def setup_scenario(self, scenario: MultimodalScenario):
        """Update runtime features based on scenario."""
        if scenario.chunked_prefill:
            self.runtime_features = AttentionRuntimeFeatures(chunked_prefill=True, chunk_size=8192)
        elif scenario.kv_cache_reuse:
            self.runtime_features = AttentionRuntimeFeatures(cache_reuse=True, chunk_size=8192)
        self.init_kv_cache_manager(scenario)
        self.init_attn_metadata(scenario)

    def test_all(self) -> None:
        """Test all scenarios defined in get_scenarios()."""
        scenarios = self.get_scenarios()
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                self.setup_scenario(scenario)
                print(f"\n========== Testing scenario: {scenario} ==========")
                result = self.run_scenario_test(scenario)
                self.assertTrue(result, f"========== Scenario failed: {scenario} ==========\n")
                print(f"========== Scenario passed: {scenario} ==========\n")
