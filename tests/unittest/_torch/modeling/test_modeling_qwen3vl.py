# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from _torch.helpers import create_mock_cuda_graph_runner
from _torch.modeling.test_modeling_multimodal import (
    MultimodalScenario,
    TestModelingMultimodal,
    check_multimodal_constructor_admission,
    tiny_qwen_vision_config,
    tiny_text_config,
)
from PIL import Image
from transformers import PretrainedConfig, PreTrainedTokenizerFast, Qwen2Tokenizer, Qwen3VLConfig
from transformers import Qwen3VLForConditionalGeneration as HFQwen3VLForConditionalLM
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from utils.llm_data import get_checkpoint, llm_models_root

from tensorrt_llm import mpi_rank
from tensorrt_llm._torch.model_config import (
    ModelConfig,
    _validate_encoder_attention_backend_support,
)
from tensorrt_llm._torch.models import modeling_multimodal_utils, modeling_qwen2vl, modeling_qwen3vl
from tensorrt_llm._torch.models.checkpoints.hf.qwen3vl_weight_mapper import Qwen3VLHfWeightMapper
from tensorrt_llm._torch.models.modeling_cosmos3 import Cosmos3InputProcessor
from tensorrt_llm._torch.models.modeling_cosmos3_edge import (
    Cosmos3EdgeInputProcessor,
    Cosmos3EdgeVisionEncoder,
)
from tensorrt_llm._torch.models.modeling_exaone4_5 import Exaone4_5InputProcessor
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    VisionNormalization,
    normalize_vision_pixels,
    vision_normalization_from_processor,
)
from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2_5_VLModel, Qwen2VLModel
from tensorrt_llm._torch.models.modeling_qwen3vl import (
    Qwen3VisionModel,
    Qwen3VisionModelBase,
    Qwen3VLInputProcessorBase,
    Qwen3VLModel,
    Qwen3VLModelBase,
    _triton_pos_embed_interpolate,
)
from tensorrt_llm._torch.models.modeling_qwen3vl_moe import Qwen3MoeVLModel
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine.multimodal import (
    mm_item_scheduling_enabled,
    setup_mm_encoder_attn_metadata,
)
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalItemMetadata,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.inputs.registry import _MAX_EMBEDDING_MAGNITUDE
from tensorrt_llm.inputs.tokenization import MediaTokenizer
from tensorrt_llm.llmapi.llm import LLM, BaseLLM, PreprocessedInputs
from tensorrt_llm.llmapi.llm_args import MultimodalConfig, MultimodalEncoderCudaGraphConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.sampling_params import SamplingParams

QWEN3_VL_8B_CONFIG = {
    "architectures": ["Qwen3VLForConditionalGeneration"],
    "image_token_id": 151655,
    "model_type": "qwen3_vl",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "dtype": "bfloat16",
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "max_position_embeddings": 262144,
        "model_type": "qwen3_vl_text",
        "num_attention_heads": 32,
        "num_hidden_layers": 4,
        # NOTE: Only 4 layers for testing, 36 layers for full model.
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
        },
        "rope_theta": 5000000,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 151936,
    },
    "tie_word_embeddings": False,
    "transformers_version": "4.57.0.dev0",
    "video_token_id": 151656,
    "vision_config": {
        "deepstack_visual_indexes": [8, 16, 24],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_vl",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 4096,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 151653,
    "vision_start_token_id": 151652,
    "_attn_implementation": "flash_attention_2",
    "_name_or_path": str((llm_models_root() or Path()) / "Qwen3" / "Qwen3-VL-8B-Instruct"),
}


@dataclass(repr=False)
class TestQwen3VLScenario(MultimodalScenario):
    disable_fuse_rope: bool = False

    def __repr__(self) -> str:
        """Generate a human-readable string representation of the scenario."""
        features = []
        features.append(f"modality:{self.modality.lower()}")
        if self.use_cuda_graph:
            features.append("cuda_graph")
        if self.disable_fuse_rope:
            features.append("no_fuse_rope")
        if self.chunked_prefill:
            features.append("chunked_prefill")
        if self.kv_cache_reuse:
            features.append("kv_cache_reuse")
        return "-".join(features)


class TestQwen3VL(TestModelingMultimodal):
    hf_video_keeps_loader_frames = True

    def get_model_config(self):
        """Return the model configuration dictionary."""
        return QWEN3_VL_8B_CONFIG

    def get_trtllm_model_class(self):
        return Qwen3VLModel

    def get_hf_model_class(self):
        return HFQwen3VLForConditionalLM

    def get_weight_mapper_class(self):
        return Qwen3VLHfWeightMapper

    def get_model_type(self):
        return "qwen3_vl"

    def get_model_config_class(self):
        return Qwen3VLConfig

    def get_trtllm_inputs(
        self,
        input_ids,
        multimodal_params_list,
        is_gen: bool = False,
        num_cached_tokens_per_seq: List[int] = None,
        total_prompt_len: Optional[int] = None,
    ):
        trtllm_inputs = super().get_trtllm_inputs(
            input_ids,
            multimodal_params_list,
            is_gen,
            num_cached_tokens_per_seq,
            total_prompt_len=total_prompt_len,
        )

        if is_gen:
            mrope_gen_position_ids = []
            for multimodal_param in multimodal_params_list:
                mrope_gen_position_ids.append(
                    multimodal_param.multimodal_data["mrope_config"]["mrope_position_deltas"]
                )
            mrope_gen_position_ids = torch.cat(mrope_gen_position_ids, dim=-1).to(self.device)
            trtllm_inputs["position_ids"] = (
                (trtllm_inputs["position_ids"] + mrope_gen_position_ids).expand(3, -1, 1).cuda()
            )
            gen_multimodal_params_list = []
            for multimodal_param in multimodal_params_list:
                multimodal_param.strip_for_generation()
                multimodal_param.to_device(
                    "multimodal_data",
                    self.device,
                    pin_memory=True,
                    target_keywords=["mrope_config.mrope_position_deltas"],
                )
                gen_multimodal_params_list.append(multimodal_param)
            trtllm_inputs["multimodal_params"] = gen_multimodal_params_list
            trtllm_inputs["mrope_delta_read_seq_slots"] = torch.arange(
                len(multimodal_params_list), device=self.device, dtype=torch.long
            )
        else:
            # Mrope position ids. For chunked prefill / KV cache reuse we must
            # mirror production `ModelEngine` behavior and slice the
            # request's full `mrope_position_ids` to the current chunk's
            # range -- the model now indexes mrope cos/sin by batch-flat
            # per-token index, so the position_ids tensor must contain only
            # the tokens of the current forward (chunk-local) with their
            # correct (T, H, W) values.
            chunk_len = input_ids.shape[-1]
            if num_cached_tokens_per_seq is None:
                begin_offsets = [0] * len(multimodal_params_list)
            elif isinstance(num_cached_tokens_per_seq, int):
                begin_offsets = [num_cached_tokens_per_seq] * len(multimodal_params_list)
            else:
                begin_offsets = list(num_cached_tokens_per_seq)
            mrope_position_ids = []
            for multimodal_param, begin in zip(multimodal_params_list, begin_offsets):
                full_mrope = multimodal_param.multimodal_data["mrope_config"]["mrope_position_ids"]
                mrope_position_ids.append(full_mrope[:, :, begin : begin + chunk_len])
            position_ids = torch.cat(mrope_position_ids, dim=-1)
            position_ids = position_ids.cuda()
            trtllm_inputs["position_ids"] = position_ids
            trtllm_inputs["mrope_delta_write_seq_slots"] = torch.arange(
                len(multimodal_params_list), device=self.device, dtype=torch.long
            )

        return trtllm_inputs

    def init_kv_cache_manager(self, scenario: TestQwen3VLScenario):
        """NOTE: Exactly the same as the parent class method, but with the mrope flag set to True for Qwen3-VL model."""
        cache_config = self.get_kv_cache_config(scenario)
        tokens_per_block = cache_config["tokens_per_block"]
        max_seq_len = cache_config["max_seq_len"]
        batch_size = cache_config["batch_size"]

        num_blocks = (max_seq_len + tokens_per_block - 1) // tokens_per_block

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
            # NOTE: Qwen3-VL model uses mrope
            use_mrope=True,
        )

    def run_trtllm_forward(self, trtllm_inputs, use_cuda_graph: bool = False):
        """NOTE: Exactly the same as the parent class method, but with the mrope flag set to True for Qwen3-VL model."""
        if not use_cuda_graph:
            trtllm_inputs["attn_metadata"].prepare()
            return self.trtllm_model.forward(**trtllm_inputs)
        else:
            # NOTE: Qwen3-VL model uses mrope
            graph_runner = create_mock_cuda_graph_runner(1, True)
            trtllm_inputs["attn_metadata"] = trtllm_inputs[
                "attn_metadata"
            ].create_cuda_graph_metadata(1)

            # Prepare metadata before capture (like in working Qwen2.5-VL test)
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

    def get_scenarios(self) -> List[TestQwen3VLScenario]:
        scenarios = [
            # ==== Modality Sanity Checks ====
            TestQwen3VLScenario(
                modality="image",
                use_cuda_graph=False,
                disable_fuse_rope=False,
                chunked_prefill=False,
                kv_cache_reuse=False,
            ),
            TestQwen3VLScenario(
                modality="video",
                use_cuda_graph=False,
                disable_fuse_rope=False,
                chunked_prefill=False,
                kv_cache_reuse=False,
            ),
            TestQwen3VLScenario(
                modality="multiple_image",
                use_cuda_graph=False,
                disable_fuse_rope=False,
                chunked_prefill=False,
                kv_cache_reuse=False,
            ),
            # ==== CUDA Graph Scenarios ====
            TestQwen3VLScenario(
                modality="image",
                use_cuda_graph=True,
                disable_fuse_rope=False,
                chunked_prefill=False,
                kv_cache_reuse=False,
            ),
        ]
        # Paged context FMHA (triggered by chunked_prefill / kv_cache_reuse)
        # is forced on for correctness on Hopper (SM90); the trtllm-gen
        # kernel set on Blackwell (SM100) falls back to an unfused MHA path
        # whose output diverges from the non-paged context kernel. Gate
        # those scenarios to SM90 until the Blackwell fallback matches.
        if torch.cuda.is_available() and get_sm_version() == 90:
            scenarios.extend(
                [
                    # ==== Chunked Prefill Scenarios ====
                    TestQwen3VLScenario(
                        modality="image",
                        use_cuda_graph=False,
                        disable_fuse_rope=False,
                        chunked_prefill=True,
                        kv_cache_reuse=False,
                    ),
                    # ==== KV Cache Reuse Scenarios ====
                    TestQwen3VLScenario(
                        modality="image",
                        use_cuda_graph=False,
                        disable_fuse_rope=False,
                        chunked_prefill=False,
                        kv_cache_reuse=True,
                    ),
                ]
            )
        # ==== Disable fuse rope scenarios ====
        # Run last: setup_scenario rebuilds trtllm_model with
        # disable_fuse_rope=True for this scenario, and the rebuild is not
        # undone afterwards. Keeping it at the tail prevents the rebuilt
        # model from leaking into chunked-prefill / kv-cache-reuse
        # scenarios (where it surfaces as a cos/sin vs. q/k seq-len
        # mismatch in MRotaryEmbedding.forward).
        scenarios.append(
            TestQwen3VLScenario(
                modality="image",
                use_cuda_graph=False,
                disable_fuse_rope=True,
                chunked_prefill=False,
                kv_cache_reuse=False,
            )
        )
        return scenarios

    def get_hf_inputs(self, modality: str, prompt, media):
        processor_inputs = super().get_hf_inputs(modality, prompt, media)

        # For video: the parent class already deleted mm_token_type_ids, which
        # causes HF to fall back to 1D position IDs (no MRope). Qwen3VL encodes
        # video frames as separate timestamp-separated vision segments, so the
        # correct approach is to compute 3D MRope position IDs via TRT-LLM's
        # get_rope_index (which expands video_grid_thw per-frame) and pass them
        # explicitly to HF's forward(), bypassing compute_3d_position_ids.
        if modality == "video" and "video_grid_thw" in processor_inputs:
            position_ids, _ = Qwen3VLInputProcessorBase.get_rope_index(
                self.hf_config,
                processor_inputs["input_ids"],
                image_grid_thw=processor_inputs.get("image_grid_thw"),
                video_grid_thw=processor_inputs["video_grid_thw"],
                attention_mask=processor_inputs.get("attention_mask"),
            )
            processor_inputs["position_ids"] = position_ids.to(processor_inputs["input_ids"].device)

        return processor_inputs

    def setup_scenario(self, scenario: TestQwen3VLScenario):
        super().setup_scenario(scenario)
        if scenario.disable_fuse_rope:
            self.trtllm_model, self.model_config = self.create_trtllm_model(
                load_weights=True,
                hf_model_state_dict=self.hf_model.state_dict(),
                disable_fuse_rope=True,
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("wrapper_cls", "architecture"),
    [
        (Qwen2VLModel, "Qwen2VLForConditionalGeneration"),
        (Qwen2_5_VLModel, "Qwen2_5_VLForConditionalGeneration"),
    ],
)
def test_qwenvl_breakable_prefill_rejects_custom_decoder(monkeypatch, wrapper_cls, architecture):
    from _torch.helpers import check_breakable_prefill_startup

    from tensorrt_llm._torch.models.modeling_qwen import Qwen2ForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import MODEL_CLASS_MAPPING

    class CustomDecoder(Qwen2ForCausalLM):
        pass

    class CustomWrapper(wrapper_cls):
        pass

    # A local encoder keeps the wrapper on the staged-input path. A stand-in replaces the tower.
    monkeypatch.setattr(modeling_qwen2vl, "Qwen2VisionModelBase", lambda *args: torch.nn.Identity())
    # Checking Qwen2 must leave an unrelated lazy decoder registration untouched.
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.models.modeling_exaone4", None)
    config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=[architecture],
            image_token_id=1,
            hidden_size=4,
            vocab_size=8,
            num_hidden_layers=0,
            rms_norm_eps=1e-6,
            dtype=torch.bfloat16,
        )
    )
    stock = wrapper_cls(config, disable_fuse_rope=True)
    assert type(stock.language_model) is Qwen2ForCausalLM
    check_breakable_prefill_startup(stock)

    wrapped = CustomWrapper(config, disable_fuse_rope=True)
    wrapped.language_model.model = torch.nn.Identity()
    check_breakable_prefill_startup(wrapped)

    monkeypatch.setitem(MODEL_CLASS_MAPPING, "Qwen2ForCausalLM", CustomDecoder)
    custom = wrapper_cls(config, disable_fuse_rope=True)
    assert type(custom.language_model) is CustomDecoder
    with pytest.raises(ValueError, match="CustomDecoder comes from a custom module"):
        check_breakable_prefill_startup(custom)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "architecture", ["Qwen2VLForConditionalGeneration", "Qwen2_5_VLForConditionalGeneration"]
)
def test_multimodal_constructor_admission(
    monkeypatch: pytest.MonkeyPatch, architecture: str
) -> None:
    from transformers import Qwen2_5_VLConfig, Qwen2VLConfig

    if architecture == "Qwen2VLForConditionalGeneration":
        # The HF vision transformer requires FlashAttention even with zero vision layers.
        monkeypatch.setattr(
            modeling_qwen2vl, "Qwen2VisionTransformerPretrainedModel", torch.nn.Identity
        )
        config_cls = Qwen2VLConfig
    else:
        config_cls = Qwen2_5_VLConfig
    config = config_cls(
        text_config=tiny_text_config(), vision_config=tiny_qwen_vision_config(monkeypatch)
    )
    check_multimodal_constructor_admission(architecture, config)


@pytest.mark.cpu_only
def test_qwen25vl_breakable_prefill_rejects_decoder_equal_by_name():
    from _torch.helpers import check_breakable_prefill_startup, make_stand_in_multimodal_model

    from tensorrt_llm._torch.models.modeling_qwen import Qwen2ForCausalLM as StockDecoder
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM

    class ArchitectureMeta(type(DecoderModelForCausalLM)):
        def __eq__(cls, other):
            if not isinstance(other, type):
                return NotImplemented
            return cls.__name__ == other.__name__

        def __hash__(cls):
            return hash(StockDecoder)

    class Qwen2ForCausalLM(DecoderModelForCausalLM, metaclass=ArchitectureMeta):
        pass

    assert Qwen2ForCausalLM is not StockDecoder
    assert Qwen2ForCausalLM == StockDecoder
    model = make_stand_in_multimodal_model(Qwen2_5_VLModel, Qwen2ForCausalLM, torch.nn.Identity())
    with pytest.raises(ValueError, match="Qwen2ForCausalLM comes from a custom module"):
        check_breakable_prefill_startup(model)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("wrapper_cls", "decoder_arch"),
    [(Qwen2_5_VLModel, "Qwen2ForCausalLM"), (Qwen3VLModel, "Qwen3ForCausalLM")],
)
def test_qwenvl_breakable_prefill_rejects_custom_language_model(
    wrapper_cls: type, decoder_arch: str
) -> None:
    from _torch.helpers import check_breakable_prefill_startup, make_stand_in_multimodal_model

    from tensorrt_llm._torch.models.modeling_utils import (
        DecoderModelForCausalLM,
        get_registered_model_class,
    )

    class CustomWrapper(wrapper_cls):
        @property
        def language_model(self) -> DecoderModelForCausalLM:
            return self.adapter

    class CustomDecoder(DecoderModelForCausalLM):
        pass

    decoder_cls = get_registered_model_class(decoder_arch)
    assert decoder_cls is not None
    model = make_stand_in_multimodal_model(CustomWrapper, decoder_cls, torch.nn.Identity())
    adapter = object.__new__(CustomDecoder)
    torch.nn.Module.__init__(adapter)
    adapter.model = torch.nn.Identity()
    model.adapter = adapter
    with pytest.raises(ValueError, match="CustomDecoder comes from a custom module"):
        check_breakable_prefill_startup(model)


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_levels", [0, 2])
def test_qwen3vl_breakable_inputs_text_clears_stale_visual_features(num_levels):
    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    embedding = torch.nn.Embedding(16, 4)
    model.llm = SimpleNamespace(model=SimpleNamespace(embed_tokens=embedding))
    model.deepstack_num_level = num_levels
    buffer_ptr = None
    if num_levels:
        deepstack_buffer = torch.full((num_levels, 8, 4), 7.0)
        model.deepstack_input_embeds = deepstack_buffer
        buffer_ptr = deepstack_buffer.untyped_storage().data_ptr()
    input_ids = torch.tensor([1, 2, 3])
    inputs = {"input_ids": input_ids, "inputs_embeds": None, "deepstack_embeds": []}

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    assert prepared is not inputs
    assert inputs["input_ids"] is input_ids
    assert inputs["inputs_embeds"] is None
    assert inputs["deepstack_embeds"] == []
    assert prepared["input_ids"] is None
    torch.testing.assert_close(prepared["inputs_embeds"], embedding(input_ids), atol=0, rtol=0)
    assert len(prepared["deepstack_embeds"]) == num_levels
    for feature in prepared["deepstack_embeds"]:
        torch.testing.assert_close(feature, torch.zeros(3, 4), atol=0, rtol=0)
        assert feature.untyped_storage().data_ptr() == buffer_ptr


QwenVLBase = modeling_qwen2vl.Qwen2VLModelBase | Qwen3VLModelBase


def _cpu_mrope_model(
    monkeypatch: pytest.MonkeyPatch, owner: type[QwenVLBase], *, disable_fuse_rope: bool = False
) -> QwenVLBase:
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

    from tensorrt_llm._torch.attention.backends.interface import RopeParams
    from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding

    if owner is modeling_qwen2vl.Qwen2VLModelBase:
        hf = Qwen2_5_VLConfig(architectures=["Qwen2_5_VLForConditionalGeneration"])
    else:
        hf = Qwen3VLConfig.from_dict(copy.deepcopy(QWEN3_VL_8B_CONFIG))
        assert isinstance(hf.vision_config, Qwen3VLVisionConfig)
        hf.vision_config.deepstack_visual_indexes = []
    hf._attn_implementation = "eager"
    config = ModelConfig(pretrained_config=hf, max_num_tokens=8, disable_mm_encoder=True)

    # Exercise the real wrapper and engine setup with small, deterministic CPU weights.
    def language_model(config: ModelConfig) -> torch.nn.Embedding:
        llm = torch.nn.Embedding.from_pretrained(torch.ones(1, 2))
        llm.config = config.pretrained_config
        llm.infer_max_seq_len = lambda: 32
        return llm

    def init_mrope_embedding(model: QwenVLBase, config: ModelConfig) -> None:
        model.rotary_emb = MRotaryEmbedding(
            RopeParams(dim=6, max_positions=config.max_num_tokens),
            head_dim=6,
            mrope_section=[1, 1, 1],
        )

    for factory in ("zeros", "empty", "tensor"):
        original = getattr(torch, factory)
        monkeypatch.setattr(
            torch, factory, lambda *args, op=original, **kw: op(*args, **(kw | {"device": "cpu"}))
        )
    module = modeling_qwen2vl if owner is modeling_qwen2vl.Qwen2VLModelBase else modeling_qwen3vl
    monkeypatch.setattr(module.AutoModelForCausalLM, "from_config", language_model)
    monkeypatch.setattr(owner, "init_mrope_embedding", init_mrope_embedding)
    return owner(config, disable_fuse_rope=disable_fuse_rope)


def _mrope_engine_on_cpu(
    monkeypatch: pytest.MonkeyPatch, owner: type[QwenVLBase], overlap: bool
) -> ModelEngine:
    from tensorrt_llm._torch.pyexecutor import model_engine
    from tensorrt_llm.llmapi.llm_args import (
        GenPreemptionConfig,
        KvCacheConfig,
        SchedulerConfig,
        TorchLlmArgs,
    )

    monkeypatch.setenv("TLLM_GEN_ADMISSION_TTFT_PERCENTILE", "90")
    args = TorchLlmArgs(
        model="dummy",
        max_batch_size=8,
        max_num_tokens=8,
        disable_overlap_scheduler=not overlap,
        disable_mm_encoder=True,
        kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
        scheduler_config=SchedulerConfig(gen_preemption=GenPreemptionConfig(tpot_budget=0.25)),
    )
    monkeypatch.setattr(model_engine, "init_process_setup", lambda *args: None)
    monkeypatch.setattr(model_engine, "create_input_processor", lambda *args, **kwargs: None)
    # Keep the engine-to-runner handoff while skipping the runner's CUDA allocations.
    runner = MagicMock()
    monkeypatch.setattr(
        model_engine.ModelEngine,
        "_initialize_runner",
        lambda engine, _: engine._initialize_decoder_runner(runner),
    )
    model = _cpu_mrope_model(monkeypatch, owner)
    engine = model_engine.ModelEngine(
        model_path="dummy", llm_args=args, mapping=model.model_config.mapping, model=model
    )
    assert runner.call_args.kwargs["mrope_deltas"] is engine.mrope_deltas is model._mrope_deltas
    return engine


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "owner", [modeling_qwen2vl.Qwen2VLModelBase, modeling_qwen3vl.Qwen3VLModelBase]
)
@pytest.mark.parametrize("overlap,seats", [(False, 11), (True, 19)])
def test_mrope_cache_covers_resident_and_dummy_slots(
    monkeypatch: pytest.MonkeyPatch, owner: type[QwenVLBase], overlap: bool, seats: int
) -> None:
    engine = _mrope_engine_on_cpu(monkeypatch, owner, overlap)
    cache = engine.mrope_deltas
    assert cache is not None and cache.shape == (engine.max_num_seq_slots + 1,) == (seats + 1,)
    assert isinstance(engine.model, owner)
    param = MultimodalParams(
        multimodal_data={
            "mrope_config": {"mrope_position_deltas": torch.tensor([-7], dtype=torch.int32)}
        }
    )
    config = engine.model.prepare_mrope_config(
        [param],
        2,
        torch.zeros(3, 1, 2, dtype=torch.int32),
        mrope_delta_write_seq_slots=torch.tensor([seats - 1]),
        mrope_delta_read_seq_slots=torch.tensor([seats - 1, seats]),
    )
    assert config["mrope_position_deltas"].tolist() == [[-7], [0]]
    assert cache[-2:].tolist() == [-7, 0]


@pytest.mark.cpu_only
def test_standalone_mrope_model_borrows_its_delta_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor.engine.multimodal import maybe_bind_mrope_delta_cache

    model = _cpu_mrope_model(monkeypatch, Qwen3VLModelBase)
    assert model._mrope_deltas is None
    positions = torch.tensor([[[0, 1]], [[0, 2]], [[0, 3]]], dtype=torch.int32)
    config = model.prepare_mrope_config([], 0, positions)
    cos, sin = model.rotary_emb.get_cos_sin(positions)
    torch.testing.assert_close(
        config["mrope_rotary_cos_sin"], torch.stack((cos, sin), dim=-1).view(1, -1), rtol=0, atol=0
    )
    cache = maybe_bind_mrope_delta_cache(model, 2)
    assert cache is not None and model._mrope_deltas is cache
    unfused = _cpu_mrope_model(monkeypatch, Qwen3VLModelBase, disable_fuse_rope=True)
    assert maybe_bind_mrope_delta_cache(unfused, 2) is None


@pytest.mark.cpu_only
def test_mrope_engine_seat_count_preserves_weight_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.weight_sharing.weight_manifest import (
        build_weight_manifest,
        compare_weight_manifests,
    )

    owner = modeling_qwen3vl.Qwen3VLModelBase
    first, second = (_mrope_engine_on_cpu(monkeypatch, owner, overlap) for overlap in (False, True))
    assert first.max_num_seq_slots != second.max_num_seq_slots
    assert first.mrope_deltas is not None
    first.mrope_deltas[0] = 7
    baseline = build_weight_manifest(first.model)
    actual = build_weight_manifest(second.model)
    assert "llm.weight" in baseline.entries_by_fqn()
    assert "_mrope_deltas" not in baseline.entries_by_fqn()
    diff = compare_weight_manifests(baseline, actual)
    assert diff.is_empty, diff.describe("first", "second")


@pytest.mark.cpu_only
@pytest.mark.parametrize("owner_cls", [Qwen2_5_VLModel, Qwen3VLModel])
@pytest.mark.parametrize("num_generations", [0, 1, 3])
def test_qwenvl_breakable_inputs_pad_mrope_generation_deltas(owner_cls, num_generations):
    model = owner_cls.__new__(owner_cls)
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = 0
    num_tokens = 5
    mrope_config = {"mrope_rotary_cos_sin": torch.randn(1, 20)}
    deltas = torch.tensor([-3, 0, 7], dtype=torch.int32)[:num_generations].view(-1, 1)
    if num_generations:
        mrope_config["mrope_position_deltas"] = deltas
    inputs = {"inputs_embeds": torch.randn(num_tokens, 4), "mrope_config": mrope_config}

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    # The deltas take the token count's shape, so one graph per token count serves every batch.
    padded = prepared["mrope_config"]["mrope_position_deltas"]
    assert padded.shape == (num_tokens, 1)
    assert padded.dtype == torch.int32
    # Generation kernels index the deltas from zero, without a context-request offset.
    torch.testing.assert_close(padded[:num_generations], deltas, atol=0, rtol=0)
    torch.testing.assert_close(
        padded[num_generations:], torch.zeros(num_tokens - num_generations, 1, dtype=torch.int32)
    )
    assert prepared["mrope_config"] is not mrope_config
    assert prepared["mrope_config"]["mrope_rotary_cos_sin"] is mrope_config["mrope_rotary_cos_sin"]
    if num_generations:
        assert mrope_config["mrope_position_deltas"] is deltas
    else:
        assert "mrope_position_deltas" not in mrope_config


@pytest.mark.cpu_only
@pytest.mark.parametrize("owner_cls", [Qwen2_5_VLModel, Qwen3VLModel])
@pytest.mark.parametrize("mrope_config", [None, {}])
def test_qwenvl_breakable_inputs_leave_unfused_mrope_unchanged(owner_cls, mrope_config):
    model = owner_cls.__new__(owner_cls)
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = 0
    inputs = {"inputs_embeds": torch.randn(3, 4), "mrope_config": mrope_config}

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    assert prepared["mrope_config"] is mrope_config


@pytest.mark.cpu_only
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen35_breakable_inputs_match_while_media_requests_decode(moe) -> None:
    """Qwen3.5 has no cos/sin table, so its MRoPE deltas exist only while a media request
    decodes. The body reads neither them nor the token IDs, so a mixed batch must still
    match the captured inputs and replay."""
    from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen3_5MoeVLModel, Qwen3_5VLModel
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import _find_input_mismatch

    model_cls = Qwen3_5MoeVLModel if moe else Qwen3_5VLModel
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = 0

    def prepare(mrope_config):
        return model.prepare_breakable_cuda_graph_inputs(
            {
                "inputs_embeds": torch.zeros(4, 2),
                "position_ids": torch.zeros((3, 1, 4), dtype=torch.int32),
                "mrope_config": mrope_config,
                "orig_input_ids": torch.arange(4),
            }
        )

    captured = prepare({})
    mixed = prepare({"mrope_position_deltas": torch.ones((1, 1), dtype=torch.int32)})

    assert "mrope_config" not in mixed and "orig_input_ids" not in mixed
    assert _find_input_mismatch(captured, mixed) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("family", "num_levels"),
    [
        ("qwen2", 0),
        ("qwen2.5", 0),
        ("qwen3", 0),
        ("qwen3", 2),
        ("qwen3_moe", 2),
        ("cosmos3", 2),
        ("qwen3_5", 0),
        ("qwen3_5_moe", 0),
        ("cosmos3_edge", 0),
        ("exaone4_5", 0),
    ],
)
@torch.inference_mode()
def test_qwenvl_opted_in_decoder_captures_and_refreshes(family, num_levels):
    from _torch.helpers import (
        check_breakable_prefill_startup,
        check_stand_in_body_replay,
        make_breakable_prefill_runner,
        make_stand_in_multimodal_model,
    )

    from tensorrt_llm._torch.models.modeling_cosmos3 import Cosmos3Model
    from tensorrt_llm._torch.models.modeling_cosmos3_edge import (
        Cosmos3EdgeForCausalLM,
        Cosmos3EdgeModel,
    )
    from tensorrt_llm._torch.models.modeling_exaone4 import Exaone4ForCausalLM
    from tensorrt_llm._torch.models.modeling_exaone4_5 import Exaone4_5_ForConditionalGeneration
    from tensorrt_llm._torch.models.modeling_qwen import Qwen2ForCausalLM
    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2_5_VLModel, Qwen2VLModel
    from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3ForCausalLM
    from tensorrt_llm._torch.models.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeVLModel,
        Qwen3_5VLModel,
    )
    from tensorrt_llm._torch.models.modeling_qwen3_moe import Qwen3MoeForCausalLM

    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.forward_calls = 0
            self.embed_tokens = torch.nn.Embedding(8, 4, device="cuda")

        def forward(self, input_ids=None, inputs_embeds=None, deepstack_embeds=()):
            self.forward_calls += 1
            output = inputs_embeds + 1
            for feature in deepstack_embeds:
                output = output + feature
            return output

    owner_cls, decoder_cls = {
        "qwen2": (Qwen2VLModel, Qwen2ForCausalLM),
        "qwen2.5": (Qwen2_5_VLModel, Qwen2ForCausalLM),
        "qwen3": (Qwen3VLModel, Qwen3ForCausalLM),
        "qwen3_moe": (Qwen3MoeVLModel, Qwen3MoeForCausalLM),
        "cosmos3": (Cosmos3Model, Qwen3ForCausalLM),
        "qwen3_5": (Qwen3_5VLModel, Qwen3_5ForCausalLM),
        "qwen3_5_moe": (Qwen3_5MoeVLModel, Qwen3_5MoeForCausalLM),
        "cosmos3_edge": (Cosmos3EdgeModel, Cosmos3EdgeForCausalLM),
        "exaone4_5": (Exaone4_5_ForConditionalGeneration, Exaone4ForCausalLM),
    }[family]
    body = Body()
    owner = make_stand_in_multimodal_model(owner_cls, decoder_cls, body)
    owner.deepstack_num_level = num_levels
    owner.deepstack_input_embeds = torch.zeros((num_levels, 4, 4), device="cuda")
    check_breakable_prefill_startup(owner)
    runner = make_breakable_prefill_runner(owner, 4)
    assert runner.stages_inputs

    def image_step(inputs):
        inputs["inputs_embeds"] = torch.full((4, 4), 3.0, device="cuda")
        # As in `_fuse_multimodal_embeddings`, image features are views of the wrapper's
        # DeepStack buffer, and the text batch below reuses that buffer.
        owner.deepstack_input_embeds.fill_(5.0)
        inputs["deepstack_embeds"] = list(owner.deepstack_input_embeds.unbind(0))
        return torch.full((4, 4), 4.0 + 5 * num_levels, device="cuda")

    def text_step(inputs):
        # A text batch replays the same graph on the wrapper's token embeddings.
        input_ids = torch.tensor([1, 5, 2, 7], device="cuda")
        inputs.update(input_ids=input_ids, inputs_embeds=None, deepstack_embeds=[])
        return body.embed_tokens(input_ids) + 1

    inputs = {
        "inputs_embeds": torch.zeros((4, 4), device="cuda"),
        "deepstack_embeds": list(owner.deepstack_input_embeds.fill_(1.0).unbind(0)),
    }
    check_stand_in_body_replay(runner, body, inputs, [image_step, text_step], num_tokens=4)


@pytest.mark.post_merge
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("attn_backend", ["TRTLLM", "FLASHINFER"])
@torch.inference_mode()
def test_qwen3vl_decoder_replays_breakable_prefill_graph(attn_backend):
    """A real two-layer Qwen3 decoder in the Qwen3-VL wrapper captures once, then replays new
    embeddings and token ids exactly as eager runs them, with both attention backends that run
    through the attention custom op under the graph."""
    import weakref

    from _torch.helpers import check_breakable_prefill_replay
    from transformers import Qwen3Config

    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3ForCausalLM
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.executor import KvCacheConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.mapping import Mapping

    config = Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=32,
        rope_scaling=None,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )
    model_config = ModelConfig(
        pretrained_config=config, attn_backend=attn_backend, max_num_tokens=4, max_seq_len=32
    )
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        with torch.device("cuda"):
            llm = Qwen3ForCausalLM(model_config).eval()
        for parameter in llm.parameters():
            if parameter.ndim == 1:
                parameter.fill_(1.0)
            else:
                parameter.normal_(mean=0.0, std=0.02)
        embeds = torch.randn((2, 4, 128), device="cuda").bfloat16()
    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    model.llm = llm
    # The startup check reads the layer registry of this config.
    model.model_config = model_config
    model.deepstack_num_level = 0

    # FlashInfer prefill reads the paged KV cache.
    kv_cache_manager = KVCacheManager(
        KvCacheConfig(max_tokens=32),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=32,
        max_batch_size=1,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.BF16,
    )
    try:
        kv_cache_manager.add_dummy_requests([0], [4])
        metadata = get_attention_backend(attn_backend).Metadata(
            seq_lens=torch.tensor([4], dtype=torch.int),
            num_contexts=1,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
            max_num_requests=1,
            max_num_tokens=4,
            kv_cache_manager=kv_cache_manager,
            request_ids=[0],
            prompt_lens=[4],
        )

        def forward(inputs):
            metadata.prepare()
            return llm(attn_metadata=metadata, return_context_logits=True, **inputs)

        positions = torch.arange(4, dtype=torch.int32, device="cuda")
        steps = [
            {"inputs_embeds": embeds[0], "position_ids": positions},
            {"inputs_embeds": embeds[1], "position_ids": positions},
            # A text batch replays the same graph on the wrapper's token embeddings.
            {"input_ids": positions + 3, "position_ids": positions},
        ]
        attrs = {**model_config.extra_attrs, "attention_metadata": weakref.ref(metadata)}
        check_breakable_prefill_replay(model, attrs, forward, steps, num_tokens=4)
    finally:
        kv_cache_manager.shutdown()


@pytest.mark.cpu_only
def test_qwenvl_breakable_graphs_read_model_buffers_in_place():
    """The DeepStack and MRoPE cos/sin inputs view model buffers that are written before each
    body call, so graphs read them in place and a step must pass that same memory."""
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph_runner import _find_input_mismatch

    def register_buffer(module: torch.nn.Module, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        buffer = torch.zeros(shape)
        module.register_buffer(name, buffer, persistent=False)
        return buffer

    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = 2
    deepstack_buffer = register_buffer(model, "deepstack_input_embeds", (2, 8, 4))
    qwen3_cos_sin = register_buffer(model, "mrope_rotary_cos_sin_workspace", (1, 64))
    qwen2_5 = Qwen2_5_VLModel.__new__(Qwen2_5_VLModel)
    torch.nn.Module.__init__(qwen2_5)
    qwen2_5_cos_sin = register_buffer(qwen2_5, "mrope_rotary_cos_sin_workspace", (1, 64))

    deepstack, cos_sin = model.breakable_cuda_graph_input_buffers()
    assert deepstack is deepstack_buffer
    assert cos_sin is qwen3_cos_sin
    (cos_sin,) = qwen2_5.breakable_cuda_graph_input_buffers()
    assert cos_sin is qwen2_5_cos_sin

    def text_step():
        # The hook clears the active DeepStack features and passes a view per level.
        return model.prepare_breakable_cuda_graph_inputs({"inputs_embeds": torch.zeros(4, 4)})

    captured = text_step()
    # As the runner records at capture: each view's address and strides.
    buffer_inputs = {
        id(feature): (feature.data_ptr(), feature.stride())
        for feature in captured["deepstack_embeds"]
    }
    moved = text_step()
    moved["deepstack_embeds"] = [feature.clone() for feature in moved["deepstack_embeds"]]

    assert _find_input_mismatch(captured, text_step(), buffer_inputs=buffer_inputs) is None
    assert (
        _find_input_mismatch(captured, moved, buffer_inputs=buffer_inputs)
        == "inputs['deepstack_embeds'][0]"
    )
    # Growing the buffer's storage moves the captured views with it, but a graph keeps the
    # address it captured.
    storage = deepstack_buffer.untyped_storage()
    storage.resize_(2 * storage.nbytes())
    assert (
        _find_input_mismatch(captured, text_step(), buffer_inputs=buffer_inputs)
        == "inputs['deepstack_embeds'][0]"
    )


@pytest.mark.cpu_only
def test_qwen3vl_breakable_inputs_preserve_fused_visual_features():
    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    embedding = torch.nn.Embedding(16, 4)
    embedding.register_forward_pre_hook(
        lambda module, args: pytest.fail("fused embeddings must not run token lookup")
    )
    model.llm = SimpleNamespace(model=SimpleNamespace(embed_tokens=embedding))
    model.deepstack_num_level = 2
    deepstack_buffer = torch.arange(64, dtype=torch.float32).view(2, 8, 4)
    model.deepstack_input_embeds = deepstack_buffer
    inputs_embeds = torch.arange(12, dtype=torch.float32).view(3, 4)
    deepstack_embeds = list(deepstack_buffer[:, :3, :].unbind(0))
    expected_features = [feature.clone() for feature in deepstack_embeds]
    inputs = {
        "input_ids": None,
        "inputs_embeds": inputs_embeds,
        "deepstack_embeds": deepstack_embeds,
    }

    prepared = model.prepare_breakable_cuda_graph_inputs(inputs)

    assert prepared["inputs_embeds"] is inputs_embeds
    assert prepared["deepstack_embeds"] is deepstack_embeds
    for actual, expected in zip(prepared["deepstack_embeds"], expected_features):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("local_encoder", [False, True])
def test_qwen3vl_cache_and_scheduler_require_local_encoder(local_encoder):
    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    model.model_config = ModelConfig(
        disable_mm_encoder=not local_encoder, multimodal_config=MultimodalConfig()
    )
    args = SimpleNamespace(
        disable_mm_encoder=not local_encoder,
        multimodal_config=model.model_config.multimodal_config,
        pipeline_parallel_size=1,
    )

    assert mm_item_scheduling_enabled(args, model) == local_encoder
    assert model.encoder_cache_active == local_encoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen3vl_deepstack_fusion_reuses_registered_buffer():
    hidden_size = 4
    num_tokens = 5
    mm_token_id = 7
    config_dict = copy.deepcopy(QWEN3_VL_8B_CONFIG)
    config_dict.update(
        image_token_id=mm_token_id,
        video_token_id=8,
        vision_start_token_id=9,
        vision_end_token_id=10,
    )
    config_dict["text_config"].update(
        hidden_size=hidden_size,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=hidden_size,
        vocab_size=32,
    )
    config_dict["vision_config"].update(
        deepstack_visual_indexes=[0, 1],
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=1,
        out_hidden_size=hidden_size,
    )
    model_config = ModelConfig(
        pretrained_config=Qwen3VLConfig.from_dict(config_dict),
        disable_mm_encoder=True,
        max_num_tokens=num_tokens,
    )
    model = Qwen3VLModel(model_config, disable_fuse_rope=True).to("cuda")

    input_ids = torch.tensor([1, mm_token_id, 2, mm_token_id, 3], device="cuda")
    text_token_indices = torch.tensor([0, 2, 4], device="cuda")
    mm_token_indices = torch.tensor([1, 3], device="cuda")
    primary_embeds = [
        torch.full(
            (2, hidden_size),
            10.0,
            dtype=model.embedding_dtype,
            device="cuda",
        )
    ]
    deepstack_embeds = [
        torch.full(
            (2, hidden_size),
            value,
            dtype=model.embedding_dtype,
            device="cuda",
        )
        for value in (20.0, 30.0)
    ]

    _, _, fused_deepstack = model._fuse_multimodal_embeddings(
        input_ids=input_ids,
        multimodal_embeddings=primary_embeds,
        mm_token_ids=model.multimodal_token_ids,
        embedding_layer=model.text_embedding_layer,
        extra_embeds=deepstack_embeds,
        text_token_indices=text_token_indices,
        mm_token_indices=mm_token_indices,
    )

    assert len(fused_deepstack) == 2
    # The returned per-level tensors must be views into the model-owned scratch
    # buffer, not newly allocated full-sequence tensors.
    assert (
        fused_deepstack[0].untyped_storage().data_ptr()
        == model.deepstack_input_embeds.untyped_storage().data_ptr()
    )
    # Sharing storage alone does not prove that fusion scattered each level to
    # the right token rows, so verify the multimodal positions independently.
    torch.testing.assert_close(
        fused_deepstack[0][mm_token_indices],
        deepstack_embeds[0],
    )
    torch.testing.assert_close(
        fused_deepstack[1][mm_token_indices],
        deepstack_embeds[1],
    )
    # The scratch buffer is reused across forwards; non-multimodal positions
    # must be cleared before every scatter to avoid leaking stale features.
    torch.testing.assert_close(
        model.deepstack_input_embeds[:, text_token_indices],
        torch.zeros(
            2,
            len(text_token_indices),
            hidden_size,
            dtype=model.embedding_dtype,
            device="cuda",
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen3vl_init_preserves_caller_quant_config():
    """Building Qwen3VLModel must not mutate the caller's quant_config."""
    hf_config = Qwen3VLConfig.from_dict(copy.deepcopy(QWEN3_VL_8B_CONFIG))
    quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
    model_config = ModelConfig(
        pretrained_config=hf_config,
        quant_config=quant_config,
        skip_create_weights_in_init=True,
    )

    model = Qwen3VLModel(model_config)

    # Outer LLM keeps the caller's quant_config unchanged (same object, same FP8 KV-cache setting).
    assert model.model_config.quant_config is quant_config
    assert model.model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8

    # Vision encoder operates on an independent copy whose quant settings have been reset to the
    # defaults (no quantization).
    assert model.mm_encoder.model_config.quant_config is not quant_config
    assert model.mm_encoder.model_config.quant_config.kv_cache_quant_algo is None
    assert model.mm_encoder.model_config.quant_config.quant_algo is None


def test_qwen3_vision_prepare_metadata_passes_fixed_max_seq_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_max_seq_len = 65_536
    seq_lens = [256, 1024]
    metadata = object()
    calls = []

    def capture_prepare_attn_metadata(
        actual_seq_lens: List[int],
        actual_metadata: object,
        *,
        max_seq_len: int,
    ) -> object:
        calls.append((actual_seq_lens, actual_metadata, max_seq_len))
        return actual_metadata

    monkeypatch.setattr(
        modeling_qwen3vl,
        "prepare_encoder_attn_metadata",
        capture_prepare_attn_metadata,
    )
    model = Qwen3VisionModel.__new__(Qwen3VisionModel)
    torch.nn.Module.__init__(model)
    model.set_attn_max_seq_len(fixed_max_seq_len)

    result = model.prepare_attn_metadata(seq_lens, metadata)

    assert result is metadata
    assert calls == [(seq_lens, metadata, fixed_max_seq_len)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen2_5_vision_mixed_batch_attention_segments() -> None:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    model = modeling_qwen2vl.Qwen2_5_VisionModel.__new__(modeling_qwen2vl.Qwen2_5_VisionModel)
    torch.nn.Module.__init__(model)
    model.metadata_cls = TrtllmAttentionMetadata
    metadata = model.metadata_cls(max_num_requests=1, max_num_tokens=4, kv_cache_manager=None)
    # The image and the video each fit on their own. Their combined call has two segments.
    metadata = model.prepare_attn_metadata([4, 4], metadata, max_seq_len=4)
    assert metadata.host_request_types_runtime.tolist() == [0, 0]
    assert metadata.prompt_lens_cpu_runtime.tolist() == [4, 4]


@pytest.mark.cpu_only
def test_qwen3_vision_patch_projection_matches_conv3d() -> None:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

    config = SimpleNamespace(
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=8,
    )
    patch_embed = Qwen3VLVisionPatchEmbed(config)
    pixel_values = torch.randn(6, 3 * 2 * 4 * 4)
    expected = patch_embed(pixel_values)
    # The model must reuse the Conv3d parameters as a GEMM, not run the Conv3d.
    patch_embed.proj.register_forward_pre_hook(
        lambda module, args: pytest.fail("patch projection ran the Conv3d")
    )

    vision = Qwen3VisionModel.__new__(Qwen3VisionModel)
    torch.nn.Module.__init__(vision)
    vision.patch_embed = patch_embed
    vision.attn_metadata = object()
    vision._blocks_graph_runner = None
    vision._rope_position_ids_buffer = None
    vision.rot_pos_emb = lambda grid: (
        torch.empty(6, 0),
        torch.empty(6, 0),
    )
    vision.fast_pos_embed_interpolate = lambda grid: torch.zeros_like(expected)
    vision.prepare_attn_metadata = lambda seq_lens, metadata: metadata
    vision.blocks = torch.nn.ModuleList()
    vision._deepstack_layer_to_merger_idx = {}
    vision.merger = torch.nn.Identity()

    actual, deepstack = vision(pixel_values, torch.tensor([[1, 2, 3]]))

    torch.testing.assert_close(actual, expected)
    assert deepstack == []


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("deepstack_visual_indexes", "expected_features"), [([0], [3.0]), ([1, 0], [6.0, 4.0])]
)
def test_qwen3_vision_run_blocks_uses_encoder_graph(
    deepstack_visual_indexes: list[int], expected_features: list[float]
) -> None:
    class FakeGraphRunner:
        def __init__(self) -> None:
            self.calls = []

        def maybe_run(self, **kwargs: object) -> dict[str, torch.Tensor]:
            self.calls.append(kwargs)
            return {
                "hidden_states": torch.full((4, 8), 2.0),
                "deepstack_0": torch.full((4, 8), 3.0),
                "deepstack_1": torch.full((4, 8), 4.0),
            }

    vision = Qwen3VisionModel.__new__(Qwen3VisionModel)
    torch.nn.Module.__init__(vision)
    graph_runner = FakeGraphRunner()
    vision._blocks_graph_runner = graph_runner
    vision.deepstack_visual_indexes = deepstack_visual_indexes
    vision._deepstack_layer_to_merger_idx = {
        layer_idx: idx for idx, layer_idx in enumerate(deepstack_visual_indexes)
    }
    vision.deepstack_merger_list = torch.nn.ModuleList(
        [torch.nn.Linear(8, 8, bias=False) for _ in deepstack_visual_indexes]
    )
    with torch.no_grad():
        for idx, merger in enumerate(vision.deepstack_merger_list):
            merger.weight.copy_(torch.eye(8) * (idx + 1))
    vision.merger = torch.nn.Identity()
    metadata = SimpleNamespace(seq_lens=torch.tensor([4]))
    hidden_states = torch.ones(4, 8)
    cos = torch.ones(4, 2)
    sin = torch.zeros(4, 2)
    position_ids = torch.arange(4, dtype=torch.int32)

    output, deepstack = vision._run_blocks(hidden_states, cos, sin, position_ids, metadata)

    assert torch.equal(output, torch.full((4, 8), 2.0))
    assert len(deepstack) == len(expected_features)
    for features, expected in zip(deepstack, expected_features):
        assert torch.equal(features, torch.full((4, 8), expected))
    assert graph_runner.calls == [
        {
            "seq_lengths": [4],
            "inputs": {
                "hidden_states": hidden_states,
                "cos": cos,
                "sin": sin,
                "rope_position_ids": position_ids,
            },
        }
    ]


@pytest.mark.cpu_only
def test_qwen3_vision_run_blocks_preserves_eager_merger_order() -> None:
    events = []

    class RecordingBlock(torch.nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> torch.Tensor:
            events.append(self.name)
            return hidden_states

    class RecordingMerger(torch.nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            events.append(self.name)
            return hidden_states

    vision = Qwen3VisionModel.__new__(Qwen3VisionModel)
    torch.nn.Module.__init__(vision)
    vision._blocks_graph_runner = None
    vision.blocks = torch.nn.ModuleList([RecordingBlock("block_0"), RecordingBlock("block_1")])
    vision._deepstack_layer_to_merger_idx = {0: 0}
    vision.deepstack_merger_list = torch.nn.ModuleList([RecordingMerger("deepstack_merger")])
    vision.merger = RecordingMerger("final_merger")
    hidden_states = torch.ones(4, 8)

    vision._run_blocks(
        hidden_states,
        torch.ones(4, 2),
        torch.zeros(4, 2),
        torch.arange(4, dtype=torch.int32),
        SimpleNamespace(seq_lens=torch.tensor([4])),
    )

    assert events == ["block_0", "deepstack_merger", "block_1", "final_merger"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("attn_backend", ["TRTLLM", "FLASHINFER"])
@pytest.mark.parametrize("deepstack_visual_indexes", [[0], [1, 0]])
@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
@pytest.mark.parametrize("num_tokens", [192, 256])
def test_qwen3_vision_cuda_graph_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
    attn_backend: str,
    deepstack_visual_indexes: list[int],
    automatic: bool,
    num_tokens: int,
) -> None:
    from tensorrt_llm._torch.pyexecutor.engine.multimodal import (
        setup_mm_encoder_attn_metadata,
        setup_mm_encoder_cuda_graphs,
    )

    config_dict = copy.deepcopy(QWEN3_VL_8B_CONFIG)
    config_dict["vision_config"].update(depth=2, deepstack_visual_indexes=deepstack_visual_indexes)
    model_config = ModelConfig(
        pretrained_config=Qwen3VLConfig.from_dict(config_dict),
        attn_backend=attn_backend,
        multimodal_config=MultimodalConfig(
            encoder_cuda_graph={
                "vision": (
                    MultimodalEncoderCudaGraphConfig(max_batch_size=2)
                    if automatic
                    else MultimodalEncoderCudaGraphConfig(buckets=[(256, 1)])
                )
            }
        ),
    )
    torch.manual_seed(0)
    encoder = modeling_qwen3vl.Qwen3VisionModelBase(model_config, Qwen3VisionModel).cuda().eval()
    with torch.no_grad():
        for name, param in encoder.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.fill_(1.0)
            else:
                param.normal_(std=0.02)
    vision = encoder.visual
    setup_mm_encoder_attn_metadata(encoder, object(), 256, {"attention": 1})
    grid_thw = torch.tensor([[1, num_tokens // 16, 16]])
    pixel_values = torch.randn(num_tokens, 3 * 2 * 16 * 16, device="cuda")
    eager = encoder.encode_batched(pixel_values, grid_thw)

    if automatic:
        setup_mm_encoder_cuda_graphs(encoder, max_num_tokens=256)
    else:
        vision.enable_blocks_cuda_graph()

    def fail_eager_fallback(*args: object, **kwargs: object) -> None:
        raise AssertionError("Qwen3-VL vision CUDA graph replay fell back to eager.")

    monkeypatch.setattr(vision, "_run_encoder_blocks", fail_eager_fallback)
    graph = encoder.encode_batched(pixel_values, grid_thw)

    torch.testing.assert_close(graph, eager, rtol=5e-2, atol=5e-2)
    captured = vision._blocks_graph_runner._captured[(257, 2)]
    # Replay must refresh the device lengths read by attention, not only the host copy.
    assert captured.metadata.seq_lens_cuda.tolist() == [num_tokens, 257 - num_tokens]
    assert vision.attn_metadata.max_num_tokens == 256
    assert vision.attn_metadata.max_num_requests == 1
    assert captured.metadata.max_num_tokens == 257
    assert captured.metadata.max_num_requests == 2


def _make_vision_attention(
    fused_qkv: torch.Tensor, *, head_dim: int, support_fused_qkv: bool
) -> tuple[modeling_qwen2vl.Qwen2_5_VLVisionAttention, dict[str, object]]:
    attention = modeling_qwen2vl.Qwen2_5_VLVisionAttention.__new__(
        modeling_qwen2vl.Qwen2_5_VLVisionAttention
    )
    torch.nn.Module.__init__(attention)
    attention.head_dim = head_dim
    attention.q_size = fused_qkv.shape[-1] // 3
    attention.kv_size = attention.q_size
    attention.support_fused_qkv = support_fused_qkv
    attention.layer_idx = 0
    attention.qkv_proj = lambda hidden_states: fused_qkv
    forwarded = {}

    def forward_impl(**kwargs) -> torch.Tensor:
        forwarded.update(kwargs)
        return kwargs["q"]

    attention.forward_impl = forward_impl
    attention.o_proj = lambda output, layer_idx: output
    return attention, forwarded


@pytest.mark.cpu_only
@pytest.mark.parametrize("support_fused_qkv", [True, False])
@pytest.mark.parametrize("rope_impl", ["torch", "flash_attn", "flashinfer"])
def test_qwen2_5_vision_attention_reuses_fused_qkv(
    monkeypatch: pytest.MonkeyPatch, support_fused_qkv: bool, rope_impl: str
) -> None:
    # CPU stubs exercise kernel routing and mutation contracts, not CUDA kernels.
    monkeypatch.setattr(modeling_qwen2vl, "_flash_attn_apply_rotary", None)
    monkeypatch.setattr(modeling_qwen2vl, "IS_FLASHINFER_AVAILABLE", rope_impl == "flashinfer")
    head_dim = 64 if rope_impl == "flashinfer" else 4
    q_size = 2 * head_dim
    fused_qkv = torch.randn(3, 3 * q_size)
    attention, forwarded = _make_vision_attention(
        fused_qkv, head_dim=head_dim, support_fused_qkv=support_fused_qkv
    )
    q, k, original_v = attention.split_qkv(fused_qkv)
    original_q = q.reshape(3, 2, head_dim).clone()
    original_k = k.reshape(3, 2, head_dim).clone()
    original_v = original_v.clone()
    cos = torch.randn(3, head_dim // 2)
    sin = torch.randn(3, head_dim // 2)
    position_ids = torch.arange(3, dtype=torch.int32)
    kernel_calls = []

    def flash_attn_rope(
        tensor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        interleaved: bool,
        inplace: bool,
    ) -> torch.Tensor:
        assert not interleaved
        assert inplace
        kernel_calls.append(tensor)
        tensor.copy_(
            modeling_qwen2vl.RotaryEmbedding.apply_rotary_pos_emb(tensor, cos, sin, unsqueeze_dim=1)
        )
        return tensor

    def flashinfer_rope(
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        head_size: int,
        cos_sin_cache: torch.Tensor,
        *,
        is_neox: bool,
    ) -> None:
        assert positions is position_ids
        assert head_size == 64
        assert is_neox
        assert cos_sin_cache.dtype == torch.float32
        assert cos_sin_cache.is_contiguous()
        torch.testing.assert_close(cos_sin_cache, torch.cat((cos, sin), dim=-1))
        kernel_calls.append(query)
        for tensor in (query, key):
            tensor.copy_(
                modeling_qwen2vl.RotaryEmbedding.apply_rotary_pos_emb(
                    tensor.view(1, 3, 2, head_dim), cos, sin, unsqueeze_dim=1
                ).reshape_as(tensor)
            )

    if rope_impl == "flash_attn":
        monkeypatch.setattr(modeling_qwen2vl, "_flash_attn_apply_rotary", flash_attn_rope)
    elif rope_impl == "flashinfer":
        monkeypatch.setattr(
            modeling_qwen2vl,
            "flashinfer_apply_rope_with_cos_sin_cache_inplace",
            flashinfer_rope,
            raising=False,
        )

    expected_q = modeling_qwen2vl.RotaryEmbedding.apply_rotary_pos_emb(
        original_q.unsqueeze(0), cos, sin, unsqueeze_dim=1
    ).squeeze(0)
    expected_k = modeling_qwen2vl.RotaryEmbedding.apply_rotary_pos_emb(
        original_k.unsqueeze(0), cos, sin, unsqueeze_dim=1
    ).squeeze(0)
    output = attention.forward(
        torch.empty(3, q_size),
        attn_metadata=object(),
        position_ids=position_ids,
        position_embeddings=(cos, sin),
    )

    actual_q, actual_k, actual_v = attention.split_qkv(fused_qkv)
    torch.testing.assert_close(actual_q.reshape_as(expected_q), expected_q)
    torch.testing.assert_close(actual_k.reshape_as(expected_k), expected_k)
    torch.testing.assert_close(actual_v, original_v)
    assert len(kernel_calls) == {"torch": 0, "flash_attn": 1, "flashinfer": 1}[rope_impl]
    if support_fused_qkv:
        assert forwarded["q"] is fused_qkv
        assert forwarded["k"] is None
        assert forwarded["v"] is None
        assert output is fused_qkv
    else:
        assert forwarded["q"].is_set_to(actual_q)
        assert forwarded["k"].is_set_to(actual_k)
        assert forwarded["v"].is_set_to(actual_v)
        assert output.is_set_to(actual_q)


@pytest.fixture(
    params=[modeling_qwen3vl.Qwen3VLVisionAttention, modeling_qwen2vl.Qwen2_5_VLVisionAttention]
)
def vision_attention(request: pytest.FixtureRequest) -> modeling_qwen2vl.Qwen2_5_VLVisionAttention:
    attention = request.param.__new__(request.param)
    torch.nn.Module.__init__(attention)
    return attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(modeling_qwen2vl._flash_attn_apply_rotary is None, reason="flash_attn required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 1, 72), (7, 4, 80), (128, 16, 72), (513, 16, 80)])
@pytest.mark.parametrize("row_step", [1, 2])
def test_qwen_vl_vision_packed_rope_cuda(
    vision_attention: modeling_qwen2vl.Qwen2_5_VLVisionAttention,
    dtype: torch.dtype,
    shape: tuple[int, int, int],
    row_step: int,
) -> None:
    seq_len, num_heads, head_dim = shape
    # Include a nonzero storage offset and padding between projection rows.
    storage = torch.randn(
        seq_len * row_step + 1, 3 * num_heads * head_dim, device="cuda", dtype=dtype
    )
    original = storage.clone()
    fused_qkv = storage[1::row_step]
    expected_qkv = original[1::row_step]
    vision_attention.head_dim = head_dim
    cos = torch.randn(seq_len, head_dim // 2, device="cuda", dtype=dtype)
    sin = torch.randn_like(cos)
    rotary = modeling_qwen2vl._flash_attn_apply_rotary
    for tensor in expected_qkv.split(num_heads * head_dim, dim=-1)[:2]:
        rotary(
            tensor.view(1, seq_len, num_heads, head_dim), cos, sin, interleaved=False, inplace=True
        )

    with patch.object(modeling_qwen2vl, "_flash_attn_apply_rotary", wraps=rotary) as calls:
        vision_attention.apply_rope(
            *fused_qkv.split(num_heads * head_dim, dim=-1),
            position_embeddings=(cos, sin),
            packed_qk=fused_qkv[:, : 2 * num_heads * head_dim],
        )
    assert torch.equal(storage, original)
    assert calls.call_count == 1
    assert calls.call_args.args[0].shape == (1, seq_len, 2 * num_heads, head_dim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(modeling_qwen2vl._flash_attn_apply_rotary is None, reason="flash_attn required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["separate", "gap", "dim_stride", "different_stride"])
def test_qwen_vl_vision_rope_layout_fallback_cuda(
    vision_attention: modeling_qwen2vl.Qwen2_5_VLVisionAttention,
    dtype: torch.dtype,
    layout: str,
) -> None:
    seq_len, num_heads, head_dim = 7, 4, 80
    fused_qkv = torch.randn(seq_len, 3, num_heads, head_dim, device="cuda", dtype=dtype)
    if layout == "dim_stride":
        fused_qkv = fused_qkv[..., ::2]
    q, k, v = fused_qkv.unbind(dim=1)
    if layout == "separate":
        q, k = (
            torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(t)
            for t in (q, k)
        )
    elif layout == "gap":
        k, v = v, k
    elif layout == "different_stride":
        k = k.clone()
    original_v = v.clone()
    expected_q, expected_k = q.clone(), k.clone()
    cos = torch.randn(seq_len, q.shape[-1] // 2, device="cuda", dtype=dtype)
    sin = torch.randn_like(cos)
    rotary = modeling_qwen2vl._flash_attn_apply_rotary
    for tensor in (expected_q, expected_k):
        rotary(tensor.unsqueeze(0), cos, sin, interleaved=False, inplace=True)
    vision_attention.head_dim = q.shape[-1]

    with patch.object(modeling_qwen2vl, "_flash_attn_apply_rotary", wraps=rotary) as calls:
        actual = vision_attention.apply_rope(
            q.flatten(1), k.flatten(1), v.flatten(1), position_embeddings=(cos, sin)
        )
    assert calls.call_count == 2
    for tensor, expected in zip(actual, (expected_q, expected_k, original_v)):
        assert torch.equal(tensor, expected.flatten(1))
    assert torch.equal(v, original_v)


def test_qwen3_processor_max_pixels_maps_to_fixed_attention_capacity() -> None:
    max_pixels = 16_777_216
    expected_max_tokens_per_item = {"image": 65_536}
    processor = Qwen3VLInputProcessorBase.__new__(Qwen3VLInputProcessorBase)
    processor._config = Qwen3VLConfig.from_dict(copy.deepcopy(QWEN3_VL_8B_CONFIG))
    processor._processor = SimpleNamespace(
        image_processor=SimpleNamespace(
            size={
                "shortest_edge": 3_136,
                "longest_edge": max_pixels,
            }
        )
    )

    assert processor.get_mm_max_tokens_per_item() == expected_max_tokens_per_item


def _make_qwen_vl_embedding_processor(model: str, prompt_ids: List[int]):
    """Return a small Qwen-VL family input processor and its embedding width."""
    hidden_size = 8
    vision_config = SimpleNamespace(
        spatial_merge_size=2, temporal_patch_size=2, tokens_per_second=2
    )
    if model == "qwen3":
        vision_config.deepstack_visual_indexes = [0]
    processor_cls = {
        "qwen2": modeling_qwen2vl.Qwen2VLInputProcessorBase,
        "qwen2.5": modeling_qwen2vl.Qwen2_5VLInputProcessorBase,
        "qwen3": Qwen3VLInputProcessorBase,
        "exaone4_5": Exaone4_5InputProcessor,
    }[model]
    config = SimpleNamespace(
        torch_dtype=torch.float32,
        text_config=SimpleNamespace(
            hidden_size=hidden_size,
            vocab_size=100,
            max_position_embeddings=128000,
            dtype=torch.float32,
        ),
        vision_config=vision_config,
        image_token_id=12,
        video_token_id=14,
        vision_start_token_id=11,
        vision_end_token_id=13,
    )
    tokenizer = MagicMock()
    tokenizer.return_value.input_ids = [torch.tensor(prompt_ids)]
    tokenizer.convert_tokens_to_ids = {"<|image_pad|>": 12, "<|video_pad|>": 14}.get
    with patch("tensorrt_llm._torch.models.modeling_qwen2vl.AutoProcessor") as auto_processor:
        auto_processor.from_pretrained.return_value = MagicMock(mm_special_token_ids=None)
        processor = processor_cls("unused", config, tokenizer, trust_remote_code=True)
    # A Qwen3-VL embedding row also holds one deepstack level.
    width = hidden_size * (2 if model == "qwen3" else 1)
    return processor, width


def _make_qwen_media_processor(
    model: str, tokenizer: PreTrainedTokenizerFast | None = None
) -> modeling_qwen2vl.Qwen2VLInputProcessorBase:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        Qwen2_5_VLProcessor,
        Qwen2VLImageProcessor,
        Qwen2VLProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

    if tokenizer is None:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            unk_token="[UNK]",
            pad_token="[UNK]",
            additional_special_tokens=[
                "<|image_pad|>",
                "<|video_pad|>",
                "<|vision_start|>",
                "<|vision_end|>",
            ],
        )
    cls = {"qwen2": Qwen2VLProcessor, "qwen3": Qwen3VLProcessor}.get(model, Qwen2_5_VLProcessor)
    video_cls = Qwen3VLVideoProcessor if model == "qwen3" else Qwen2VLVideoProcessor
    hf = cls(
        image_processor=Qwen2VLImageProcessor(patch_size=16),
        video_processor=video_cls(patch_size=16),
        tokenizer=tokenizer,
    )
    processor, _ = _make_qwen_vl_embedding_processor(model, [])
    processor._processor = hf
    processor.config.image_token_id = hf.image_token_id
    processor.config.video_token_id = hf.video_token_id
    processor.config.vision_start_token_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    processor.config.vision_end_token_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    return processor


def _qwen_media_tokenizer(**kwargs: Any) -> Qwen2Tokenizer:
    from tokenizers import processors
    from tokenizers.pre_tokenizers import ByteLevel

    tokenizer = Qwen2Tokenizer(
        vocab={char: i for i, char in enumerate(sorted(ByteLevel.alphabet()))},
        merges=[],
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ],
        **kwargs,
    )
    tokenizer.backend_tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


@pytest.mark.cpu_only
def test_media_cache_preserves_streaming_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm._torch.models.modeling_minimaxm3_vl import (
        MINIMAX_M3_VL_VISION_END_TOKEN,
        MINIMAX_M3_VL_VISION_START_TOKEN,
        get_minimax_m3_vl_input_processor_cls,
    )
    from tensorrt_llm._torch.models.modeling_nemotron_h_multimodal import (
        NemotronHMultimodalInputProcessor,
    )
    from tensorrt_llm._torch.models.modeling_step3p7vl import Step3p7VLInputProcessor
    from tensorrt_llm.tokenizer import TransformersTokenizer

    raw = _qwen_media_tokenizer()
    raw.add_tokens([MINIMAX_M3_VL_VISION_START_TOKEN, MINIMAX_M3_VL_VISION_END_TOKEN])
    original = TransformersTokenizer(raw)
    ids = raw.encode("hello" * 40, add_special_tokens=False)
    assert len(ids) == 200
    config = SimpleNamespace(
        torch_dtype=torch.float32,
        text_config=SimpleNamespace(dtype=torch.float32, vocab_size=len(raw)),
        vision_config=SimpleNamespace(spatial_merge_size=2, patch_size=16),
        image_token_index=1,
        video_token_index=2,
        force_image_size=64,
        patch_size=16,
        downsample_ratio=0.5,
        img_context_token_id=1,
        img_context_token="<image>",
        video_context_token="<video>",
        norm_mean=(0.0,) * 3,
        norm_std=(1.0,) * 3,
    )
    monkeypatch.setitem(PROCESSOR_MAPPING_NAMES, "glm5_next", "Glm5NextProcessor")
    for cls in (
        Qwen3VLInputProcessorBase,
        Glm5NextInputProcessor,
        Cosmos3EdgeInputProcessor,
        Gemma4InputProcessor,
        Exaone4_5InputProcessor,
        NemotronHMultimodalInputProcessor,
        get_minimax_m3_vl_input_processor_cls(),
        Step3p7VLInputProcessor,
    ):
        # Each family tests admission separately. Exercise successful installation without weights.
        adapter = cls.media_tokenizer
        assert adapter is not None

        def install(owner: SimpleNamespace) -> None:
            owner.tokenizer = adapter(owner.tokenizer)

        hf = SimpleNamespace(tokenizer=raw, image_processor=object())
        with (
            patch("transformers.AutoProcessor.from_pretrained", return_value=hf),
            patch("transformers.AutoImageProcessor.from_pretrained", return_value=hf),
            patch(
                "tensorrt_llm._torch.models.modeling_step3p7vl.get_class_from_dynamic_module",
                return_value=SimpleNamespace,
            ),
            patch.object(adapter, "install", side_effect=install) as installed,
        ):
            for enabled in (False, True):
                proc = cls("unused", config, original, enable_tokenization_cache=enabled)
                assert proc.processor is not None  # Load lazy processors.
                assert installed.call_count == int(enabled), cls
                assert proc.tokenizer is original, cls
                assert isinstance(proc.tokenizer.tokenizer, PreTrainedTokenizerFast), cls
                text, _ = proc.tokenizer.decode_incrementally(ids, stream_interval=1)
                assert text == raw.decode(ids), cls


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2", "qwen2.5", "qwen3", "qwen4"])
def test_qwen_media_prefix_cache(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpInputProcessor

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "32")
    # Transformers merges the checkpoint's padding side into the processor's text options.
    options = {"padding_side": "left"} if model == "qwen2" else {}
    tokenizer = _qwen_media_tokenizer(**options)
    base = _make_qwen_media_processor("qwen3" if model == "qwen4" else model, tokenizer)
    cls = Qwen4ExpInputProcessor if model == "qwen4" else type(base)
    outer = copy.deepcopy(tokenizer)
    outer.add_tokens(["caller_only"])

    def make(enabled: bool) -> modeling_qwen2vl.Qwen2VLInputProcessorBase:
        hf = copy.deepcopy(base.processor)
        with patch.object(modeling_qwen2vl.AutoProcessor, "from_pretrained", return_value=hf):
            return cls("unused", base.config, outer, enable_tokenization_cache=enabled)

    off, on = make(False), make(True)
    original = getattr(off.processor, "tokenizer")
    adapter = getattr(on.processor, "tokenizer")
    assert type(original) is type(outer)
    assert repr(adapter) == repr(original)
    assert off.get_prefix_token_cache() is None
    cache = adapter._cache
    text_cache = on.get_prefix_token_cache()
    assert text_cache is not None and cache is not text_cache[0]
    media = {"image": [Image.new("RGB", (64, 64))]}
    frame = "<|vision_start|><|image_pad|><|vision_end|>"
    system = "caller_only " * 24
    history = "<|im_start|>user\nOld<|im_start|>assistant\nOK<|im_start|>user\nPicture 1: "
    prompt = system + history + frame + " tail"

    def check(text: str, **options: Any) -> list[int]:
        expected = off._preprocess(text, media, options)
        actual = on._preprocess(text, media, options)
        torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)
        return actual["input_ids"][0].tolist()

    plain = {"prompt": prompt}
    assert on(plain, SamplingParams()) == off(plain, SamplingParams())
    check(frame)
    assert cache.requests == 0
    ids = check(prompt)
    assert outer.convert_tokens_to_ids("caller_only") not in ids
    check(prompt.replace("Old", "Edited"))
    pads = ids.count(off.config.image_token_id)
    assert pads > 1
    assert check(prompt.replace("<|image_pad|>", "<|placeholder|>" * pads)) == ids
    assert (cache.hits, cache.misses) == (2, 1)
    assert check(prompt, truncation=True, max_length=len(ids) - 2) == ids[:-2]
    assert cache.requests == 3
    for processor in (off, on):
        with pytest.raises(IndexError):
            processor._preprocess(prompt + "<|image_pad|>", media, {})
    request = {"prompt_token_ids": outer.encode(prompt), "multi_modal_data": media}
    expected = off(request, SamplingParams())
    actual = on(request, SamplingParams())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0] == ids and cache.hits == 3
    # Editing the first segment leaves the others intact.
    check(prompt[:36] + "edit" + prompt[40:])
    check(prompt)
    assert (cache.hits, cache.misses) == (5, 1)
    # NFC can compose a letter across more than a token overlap of combining marks.
    tail = prompt + "A" + "\u0334" * 200
    check(tail)
    check(tail + "\u0301")
    check(system + history + history + frame)
    assert cache.hits == 8


def _install_qwen_media_tokenizer(
    processor: modeling_qwen2vl.Qwen2VLInputProcessorBase,
) -> MediaTokenizer:
    assert processor.media_tokenizer is not None
    assert processor.media_tokenizer.install(processor.processor) is None
    return getattr(processor.processor, "tokenizer")


@pytest.mark.cpu_only
def test_qwen2_media_prefix_cache_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import AutoTokenizer

    path = get_checkpoint("Qwen3/Qwen3-VL-8B-Instruct")
    # Exercise the left padding option that Qwen2-VL passes to the tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    assert tokenizer.init_kwargs["padding_side"] == "left"
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "16")
    processor = _make_qwen_media_processor("qwen2", tokenizer)
    media = {"image": [Image.new("RGB", (64, 64))]}
    first = "<|im_start|>user\nDescribe <|vision_start|><|image_pad|><|vision_end|>"
    turns = [first, first + "<|im_end|><|im_start|>assistant\nAn image."]
    expected = [processor._preprocess(text, media, {}) for text in turns]
    adapter = _install_qwen_media_tokenizer(processor)
    assert isinstance(adapter, MediaTokenizer)
    for text, plain in zip(turns, expected, strict=True):
        actual = processor._preprocess(text, media, {})
        torch.testing.assert_close(dict(actual), dict(plain), rtol=0, atol=0)
    assert (adapter._cache.hits, adapter._cache.misses) == (1, 1)


@pytest.mark.cpu_only
def test_qwen_media_prefix_cache_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "32")
    off = _make_qwen_media_processor("qwen3", _qwen_media_tokenizer())
    on = _make_qwen_media_processor("qwen3", _qwen_media_tokenizer())
    adapter = _install_qwen_media_tokenizer(on)
    cache = adapter._cache
    image = Image.new("RGB", (64, 64))
    large = Image.new("RGB", (128, 64))
    user = "<|im_start|>user\n"
    frame = "<|vision_start|><|image_pad|><|vision_end|>"
    shared = "system " * 12 + user
    first = shared + "A" + frame + "<|im_start|>assistant\n"
    two = first + "한글 e\u0301" + user + frame
    three = two + user + frame

    def check(text: str, *images: Image.Image) -> list[int]:
        media = {"image": list(images)}
        expected = off._preprocess(text, media, {})
        actual = on._preprocess(text, media, {})
        torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)
        return actual["input_ids"][0].tolist()

    check(first, image)
    pads = check(two, image, image).count(off.config.image_token_id) // 2
    with patch.object(adapter, "_plain", wraps=adapter._plain) as encode:
        ids = check(three, image, image, image)
        # Repeated images reuse the expanded pads, even at a new position.
        encode.assert_not_called()
        encode.reset_mock()
        check(shared + "B" + frame, image)
        assert encode.call_args.args[0] == ["user\nB<|vision_start|>"]
        encode.reset_mock()
        resized = check(three, image, large, image)
        assert len(encode.call_args.args[0]) == 1
        check(three.replace("한글", "edited"), image, large, image)
    assert resized.count(off.config.image_token_id) > 3 * pads
    with patch.object(adapter, "_plain", wraps=adapter._plain) as encode:
        check(three.replace(user + frame, user + "removed", 1), image, image)
        # Reuse the later message and image after the deletion.
        assert encode.call_args.args[0] == ["user\nremoved<|im_start|>"]
    check(three, image, image, image)
    check(three.replace("한글", "edited"), image, image, image)
    literal = three.replace(
        user + frame, user + frame.replace("<|image_pad|>", "<|placeholder|>" * pads), 1
    )
    assert check(literal, image, image, image) == ids
    early = frame + "reply " * 12 + user + frame
    check(early, image, image)
    hits = cache.hits
    check(early, image, large)
    assert cache.hits == hits + 1 and not cache.disabled


@pytest.mark.cpu_only
def test_qwen_media_prefix_cache_call_options(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import UserString

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "16")
    processor = _make_qwen_media_processor("qwen3", _qwen_media_tokenizer())
    hf = processor.processor
    tokenizer = getattr(hf, "tokenizer")
    custom = MagicMock(spec=type(hf), tokenizer=tokenizer)
    assert processor.media_tokenizer is not None
    processor.media_tokenizer.install(custom)
    assert custom.tokenizer is tokenizer

    adapter = _install_qwen_media_tokenizer(processor)
    reference = copy.deepcopy(tokenizer)
    parts = ["system " * 4 + "<|im_start|>", "user<|vision_start|>", "<|image_pad|><|vision_end|>"]
    parts.append("tail")
    prompt = ["".join(parts)]
    result = adapter(prompt, padding=True, padding_side="right")
    expected = reference(prompt, padding=True, padding_side="right")
    assert type(result) is type(expected) and result == expected
    assert "0/4 segments reused" in adapter._cache.summary()
    for side in ("center", UserString("left")):
        with pytest.raises((TypeError, ValueError)) as error:
            reference(prompt, padding=True, padding_side=side)
        with pytest.raises(type(error.value)) as actual:
            adapter(prompt, padding=True, padding_side=side)
        assert str(actual.value) == str(error.value)
    # HF skips direction validation when the backend already pads on the left.
    for side in ("left", UserString("left")):
        expected = reference(prompt, padding=True, padding_side=side)
        assert adapter(prompt, padding=True, padding_side=side) == expected
    # A later uncached call changes the direction back to the right.
    for call in (reference, adapter):
        call(["short"], padding=True, padding_side="right")
        with pytest.raises(TypeError):
            call(prompt, padding=True, padding_side=UserString("left"))
    assert adapter._cache.requests == 2
    with patch.object(adapter, "_tokenizer") as original:
        for args in (
            (prompt, prompt),
            (tuple(prompt),),
            (prompt * 2,),
            ([1],),
            (["user<|vision_start|>"],),
            (["system " * 4 + "<|im_start|>"],),
        ):
            assert adapter(*args, padding=True) is original.return_value
            original.assert_called_with(*args, padding=True)
        for options in (
            {"padding": False},
            {"padding": True, "padding_side": "center"},
            {"padding": True, "padding_side": UserString("left")},
            {"padding": True, "return_token_type_ids": True},
            {"padding": True, "return_tensors": "pt"},
            {"padding": True, "truncation": True},
        ):
            assert adapter(prompt, **options) is original.return_value
            original.assert_called_with(prompt, **options)


@pytest.mark.cpu_only
def test_qwen_media_prefix_cache_decline_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "48")
    frame = "<|vision_start|><|image_pad|><|vision_end|>"
    prompt = ["system " * 8 + frame]
    with patch.object(modeling_qwen2vl.logger, "warning") as warn:
        for count in (1, 2):
            processor = _make_qwen_media_processor("qwen3", _qwen_media_tokenizer())
            adapter = _install_qwen_media_tokenizer(processor)
            adapter(["system " * 8 + "<|im_start|>"], padding=False)
            adapter([frame], padding=True)
            adapter([frame + " Describe this image."], padding=True)
            adapter([frame + "<|im_start|>assistant"], padding=True)
            assert adapter._cache.requests == 0
            adapter(prompt, padding=True)
            assert warn.call_count == count - 1
            for _ in range(2):
                adapter(prompt, padding=False)
            assert warn.call_count == count
            assert "Media token cache declined" in warn.call_args.args[0]


@pytest.mark.cpu_only
def test_qwen_media_prefix_cache_fast_backend() -> None:
    from transformers import BatchEncoding

    class CustomTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args: Any, **kwargs: Any) -> BatchEncoding:
            return super().__call__(*args, return_length=True, **kwargs)

    outer = _qwen_media_tokenizer()

    def make(cls: type, enabled: bool) -> object:
        tokenizer = cls(tokenizer_object=outer.backend_tokenizer, pad_token=outer.pad_token)
        base = _make_qwen_media_processor("qwen3", tokenizer)
        with patch.object(
            modeling_qwen2vl.AutoProcessor, "from_pretrained", return_value=base.processor
        ):
            processor = type(base)("unused", base.config, outer, enable_tokenization_cache=enabled)
            return getattr(processor.processor, "tokenizer")

    logger = modeling_qwen2vl.logger
    with patch.object(logger, "_appeared_keys", set()), patch.object(logger, "log") as log:

        def warnings() -> list[str]:
            return [
                call.args[1]
                for call in log.call_args_list
                if call.args[0] == logger.WARNING and "media tokenization" in call.args[1]
            ]

        assert isinstance(make(PreTrainedTokenizerFast, True), MediaTokenizer)
        assert type(make(CustomTokenizer, False)) is CustomTokenizer
        with patch.object(Qwen3VLInputProcessorBase, "media_tokenizer", None):
            assert type(make(PreTrainedTokenizerFast, True)) is PreTrainedTokenizerFast
        assert not warnings()
        for _ in range(2):
            assert type(make(CustomTokenizer, True)) is CustomTokenizer
        assert len(warnings()) == 1
        assert "unsupported processor or tokenizer class" in warnings()[0]


@pytest.mark.cpu_only
def test_cosmos3_edge_media_prefix_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.models.modeling_cosmos3_edge import (
        Cosmos3EdgeImageProcessor,
        Cosmos3EdgeProcessor,
        Cosmos3EdgeVideoProcessor,
    )

    class CustomProcessor(Cosmos3EdgeProcessor):
        pass

    class CustomTokenizer(PreTrainedTokenizerFast):
        pass

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "16")
    source = _qwen_media_tokenizer()

    def make(processor_cls: type, tokenizer_cls: type) -> Cosmos3EdgeProcessor:
        tokenizer = tokenizer_cls(
            tokenizer_object=source.backend_tokenizer, pad_token=source.pad_token
        )
        return processor_cls(
            image_processor=Cosmos3EdgeImageProcessor(patch_size=16),
            video_processor=Cosmos3EdgeVideoProcessor(),
            tokenizer=tokenizer,
        )

    adapter = Cosmos3EdgeInputProcessor.media_tokenizer
    assert adapter is not None
    processor = make(Cosmos3EdgeProcessor, PreTrainedTokenizerFast)
    prompt = "history " * 4 + "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    image = Image.new("RGB", (64, 64))
    options = dict(images=[image], padding=True, do_resize=False, return_tensors="pt")
    expected = processor(text=[prompt], **options)
    config = _make_qwen_media_processor("qwen3").config
    original = getattr(processor, "tokenizer")
    with patch.object(modeling_qwen2vl.AutoProcessor, "from_pretrained", return_value=processor):
        off = Cosmos3EdgeInputProcessor("unused", config, source, enable_tokenization_cache=False)
        assert getattr(off.processor, "tokenizer") is original
        Cosmos3EdgeInputProcessor("unused", config, source, enable_tokenization_cache=True)
    for _ in range(2):
        actual = processor(text=[prompt], **options)
        torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)
    installed = getattr(processor, "tokenizer")
    assert isinstance(installed, MediaTokenizer) and installed._cache.hits == 1
    for custom in (
        make(CustomProcessor, PreTrainedTokenizerFast),
        make(Cosmos3EdgeProcessor, CustomTokenizer),
    ):
        original = getattr(custom, "tokenizer")
        adapter.install(custom)
        assert getattr(custom, "tokenizer") is original


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2", "qwen2.5", "qwen3"])
def test_qwen_prompt_tensor_conversion(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "32")
    processor = _make_qwen_media_processor(model, _qwen_media_tokenizer())
    hf = processor.processor
    text = "history " * 5 + "<|vision_start|><|image_pad|><|vision_end|>after"
    images = [Image.new("RGB", (32, 32))]
    expected = hf(text=[text], images=images, padding=True, return_tensors="pt")
    fields = ["input_ids", "attention_mask"]
    if model == "qwen3":
        fields.append("mm_token_type_ids")
    adapter = _install_qwen_media_tokenizer(processor)
    for _ in range(2):
        with patch.object(torch, "from_numpy", wraps=torch.from_numpy) as convert:
            actual = processor._preprocess(text, {"image": images}, {})
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0, check_stride=True)
        packed = {call.args[0].ctypes.data for call in convert.call_args_list}
        for key in fields:
            assert actual[key].data_ptr() in packed
    assert adapter._cache.hits == 1


def _select_qwen_frames(processor, component, options: dict, total: int, fps: float, cap: int):
    """The frames that the loader decodes from an encoded file."""
    from tensorrt_llm.inputs.video import VideoSamplingSpec, VideoSource, plan_video_frames

    spec = VideoSamplingSpec.from_kwargs(options)
    sampler = processor.video_frame_sampler
    return plan_video_frames(component, sampler, spec, VideoSource(total, fps), cap)


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2.5", "qwen3"])
def test_qwen_select_frames_on_source_timeline(model: str) -> None:
    from transformers.video_utils import VideoMetadata

    processor = _make_qwen_media_processor(model)
    component = processor.processor.video_processor
    component.num_frames = 6
    for total, budget, count in [(210, 17, 14), (240, 10, 10)]:
        source = VideoMetadata(total_num_frames=total, fps=30)
        expected = component.sample_frames(metadata=source, num_frames=count).tolist()
        indices = _select_qwen_frames(processor, component, {"fps": 2}, total, 30, budget)
        assert indices == expected


@pytest.mark.cpu_only
def test_qwen2_video_selection_follows_checkpoint_sampling() -> None:
    from tensorrt_llm.inputs.media_io import _select_video_frame_indices
    from tensorrt_llm.inputs.registry import INPUT_PROCESSOR_REGISTRY

    processor = _make_qwen_media_processor("qwen2.5")
    component = processor.processor.video_processor
    assert not component.do_sample_frames
    uniform = np.linspace(0, 59, 10, dtype=int).tolist()
    assert _select_qwen_frames(processor, component, {}, 60, 30, 10) == uniform
    # Without a target, the HF rule keeps every frame. The cap then spreads them uniformly.
    component.do_sample_frames = True
    assert _select_qwen_frames(processor, component, {}, 60, 30, 10) == list(range(0, 60, 6))
    # The rule rounds a count to temporal patches, within an odd cap.
    assert _select_qwen_frames(processor, component, {}, 7, 30, 7) == [0, 1, 2, 3, 4, 5]

    # A five-frame cap rounds down to four and can hide an oversized selection.
    select = INPUT_PROCESSOR_REGISTRY.video_frame_selector(processor, {"num_frames": 8})
    assert select is not None and len(select(60, 30, 10)) == 8
    with pytest.raises(ValueError, match="Decoded video frame buffers"):
        _select_video_frame_indices(
            60, 30, 10, 30, select, peak_bytes_per_frame=6, max_decoded_frame_bytes=24
        )


@pytest.mark.cpu_only
def test_qwen3_video_selection_respects_disabled_sampling() -> None:
    processor = _make_qwen_media_processor("qwen3")
    component = processor.processor.video_processor
    uniform = np.linspace(0, 59, 10, dtype=int).tolist()
    options = {"do_sample_frames": False, "num_frames": 4}
    assert _select_qwen_frames(processor, component, options, 60, 30, 10) == uniform
    component.do_sample_frames = False
    assert _select_qwen_frames(processor, component, {}, 60, 30, 10) == uniform


@pytest.mark.cpu_only
@pytest.mark.parametrize("processor_cls", [Cosmos3InputProcessor, Cosmos3EdgeInputProcessor])
def test_cosmos3_prepares_all_video_frames_by_default(processor_cls) -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import INPUT_PROCESSOR_REGISTRY

    base = _make_qwen_media_processor("qwen3")
    with patch.object(
        modeling_qwen2vl.AutoProcessor, "from_pretrained", return_value=base.processor
    ):
        processor = processor_cls("unused", base.config, base.processor.tokenizer)

    clip = VideoData(np.zeros((12, 32, 32, 3), dtype=np.uint8), {"fps": 30})
    # The loader keeps its uniform schedule, and a decoded clip keeps its frames.
    assert INPUT_PROCESSOR_REGISTRY.video_frame_selector(processor) is None
    _, frames, _ = processor._prepare_video_inputs(None, [clip], {})
    assert frames is not None and len(frames[0]) == 12
    _, frames, _ = processor._prepare_video_inputs(None, [clip], {"num_frames": 4})
    assert frames is not None and len(frames[0]) == 4


@pytest.mark.cpu_only
def test_qwen3_video_selection_uses_request_frame_limits() -> None:
    from transformers.video_utils import VideoMetadata

    processor = _make_qwen_media_processor("qwen3")
    component = processor.processor.video_processor
    source = VideoMetadata(total_num_frames=60, fps=30)
    for options, budget, count in [
        ({"fps": 1, "min_frames": 6}, 10, 6),
        ({"fps": 6, "max_frames": 5}, 10, 5),
        ({"fps": 1, "min_frames": 6}, 3, 3),
    ]:
        expected = component.sample_frames(metadata=source, num_frames=count).tolist()
        assert _select_qwen_frames(processor, component, options, 60, 30, budget) == expected


@pytest.mark.cpu_only
def test_qwen3_full_loader_clip_uses_model_timestamps() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    clip = VideoData(
        np.zeros((60, 32, 32, 3), dtype=np.uint8),
        {"total_num_frames": 60, "frames_indices": list(range(60)), "fps": 30.0},
        raw_bytes_hash="clip",
    )
    tokenizer = processor.processor.tokenizer
    with patch.object(type(tokenizer), "__call__", wraps=tokenizer.__call__) as tokenize:
        result = processor._preprocess(
            "<|vision_start|><|video_pad|><|vision_end|>", {"video": [clip]}, {}
        )
    assert result.video_grid_thw[0, 0].item() == 2
    (prompt,) = tokenize.call_args.args[0]
    assert re.findall(r"<([\d.]+) seconds>", prompt) == ["0.3", "1.6"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("nested", [False, True])
def test_qwen_video_sampling_option_validation(nested: bool) -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    clip = VideoData(np.zeros((8, 32, 32, 3), dtype=np.uint8), {"fps": 30.0})

    def frame_count(options: dict) -> int:
        if nested:
            options = {"videos_kwargs": options}
        _, frames, _ = processor._prepare_video_inputs(None, [clip], options)
        assert frames is not None
        return len(frames[0])

    for disabled in (False, None):
        assert frame_count({"do_sample_frames": disabled, "num_frames": 2}) == 8
    with pytest.raises(ValueError, match="boolean or null"):
        frame_count({"do_sample_frames": "false"})
    with pytest.raises(ValueError, match="positive integer"):
        frame_count({"num_frames": -1})
    for limit in ("min_frames", "max_frames"):
        with pytest.raises(ValueError, match=limit):
            frame_count({limit: 0})
    with pytest.raises(ValueError, match="temporal_patch_size must match"):
        frame_count({"temporal_patch_size": 1})
    assert frame_count({"temporal_patch_size": 2, "num_frames": 16}) == 8


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "indices,total,fps,seconds,starts",
    [
        (list(range(0, 16, 2)), 32, 8.0, 0.5, [0, 1, 2, 3]),
        # Repeated frames add delivered frames, not source time.
        ([0, 0, 10, 10, 20, 20, 30, 30], 40, 10.0, 1.0, [0, 2, 4, 6]),
        ([0, 0, 10, 10], 40, 10.0, 1.0, [0, 2]),
        ([0, 0, 0, 100, 100, 100], 300, 30.0, 20 / 9, [0, 4, 8]),
        # Both groups show one source instant, so they share a temporal position.
        ([0, 0, 0, 0], 300, 30.0, 0.0, [0, 0]),
    ],
    ids=["stride-two", "complete-pairs", "truncated-pairs", "truncated-triples", "one-instant"],
)
def test_qwen2_5_video_cadence_after_incomplete_decode(
    indices: list[int], total: int, fps: float, seconds: float, starts: list[int]
) -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen2.5")
    metadata = {"total_num_frames": total, "fps": fps, "frames_indices": indices}
    video = VideoData(np.zeros((len(indices), 32, 32, 3), dtype=np.uint8), metadata)
    image = Image.new("RGB", (32, 32))
    prompt = (
        "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|>"
    )
    result = processor._preprocess(
        prompt, {"image": [image], "video": [video]}, {"fps": 2, "do_sample_frames": True}
    )
    assert result.video_grid_thw[0, 0].item() == len(starts)
    assert result.second_per_grid_ts.tolist() == pytest.approx([seconds])
    positions, _ = processor.get_rope_index(
        processor.config,
        result.input_ids,
        result.image_grid_thw,
        result.video_grid_thw,
        result.attention_mask,
        result.second_per_grid_ts,
    )
    video_positions = positions[0, 0, result.input_ids[0] == processor.config.video_token_id]
    groups = video_positions.reshape(len(starts), -1)[:, 0]
    assert (groups - groups[0]).tolist() == starts


@pytest.mark.cpu_only
def test_qwen2_5_forged_fps_respects_rotary_table_at_admission() -> None:
    from tensorrt_llm._torch.pyexecutor.llm_request import (
        LlmRequest,
        LlmRequestType,
        SamplingConfig,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen2.5")
    # A synthetic container clock and a small table keep the whole regression on the CPU.
    metadata = {"total_num_frames": 8, "fps": 0.25, "frames_indices": list(range(8))}
    video = VideoData(np.zeros((8, 32, 32, 3), dtype=np.uint8), metadata)
    ids, extra = processor(
        {
            "prompt": "<|vision_start|><|video_pad|><|vision_end|>",
            "multi_modal_data": {"video": [video]},
            "mm_processor_kwargs": {"do_resize": False},
        },
        SamplingParams(),
    )
    data = extra["multimodal_data"]
    highest = int(data["mrope_config"]["mrope_position_ids"].max())
    assert highest > len(ids)
    config = PretrainedConfig(max_position_embeddings=highest)
    model = SimpleNamespace(model_config=SimpleNamespace(pretrained_config=config))
    executor = MagicMock(
        max_beam_width=1,
        _decode_only=False,
        _kv_connector_moves_kv=False,
        disable_overlap_scheduler=True,
        speculation_permanently_disabled=False,
    )
    executor.model_engine = SimpleNamespace(
        model=model, original_max_total_draft_tokens=0, spec_config=None
    )
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None

    def admit(
        max_tokens: int,
        rank_prompt_len: int | None = None,
        request_type: LlmRequestType = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION,
    ) -> int:
        request = LlmRequest(
            request_id=1,
            max_new_tokens=max_tokens,
            input_tokens=ids[:rank_prompt_len],
            sampling_config=SamplingConfig(executor.max_beam_width),
            is_streaming=False,
            llm_request_type=request_type,
            py_multimodal_data=data,
        )
        if rank_prompt_len is not None:
            request.total_input_len_cp = len(ids)
        PyExecutor._validate_request(executor, request)
        assert request.py_max_new_tokens == request.max_new_tokens
        return request.max_new_tokens

    with pytest.raises(ValueError, match="M-RoPE positions .* of the prompt"):
        admit(1)
    # The default max_tokens fills max_seq_len. Decoding stops at the end of the table.
    config.max_position_embeddings = highest + 10
    assert admit(config.max_position_embeddings - len(ids)) == 10
    config.max_position_embeddings = highest + 1
    assert admit(2) == admit(2, rank_prompt_len=len(ids) // 2) == admit(1) == 1
    executor.kv_cache_transceiver = SimpleNamespace(pipeline_transfer_enabled=False)
    generation_only = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    admit(1, request_type=generation_only)
    executor.max_beam_width = 2
    with pytest.raises(ValueError, match="M-RoPE positions"):
        admit(1, request_type=generation_only)
    executor.max_beam_width = 1
    config.max_position_embeddings += 3
    executor.model_engine.original_max_total_draft_tokens = 3
    assert admit(2) == 1
    # The overlap scheduler forwards one more step of draft tokens.
    executor.disable_overlap_scheduler = False
    with pytest.raises(ValueError, match="M-RoPE positions"):
        admit(2)
    config.max_position_embeddings = None
    assert admit(2) == 2
    # P/D generation and E/PD prefill workers hold these tensors on the device and skip the
    # check. Meta tensors stand in for CUDA and fail on any host read.
    host = data["mrope_config"]
    data["mrope_config"] = {name: value.to("meta") for name, value in host.items()}
    config.max_position_embeddings = highest
    assert admit(10) == 10
    data["mrope_config"] = host
    config.max_position_embeddings = highest + 1
    data["mrope_config"]["mrope_position_ids"] = torch.empty((3, 1, 0), dtype=torch.int32)
    admit(1)


@pytest.mark.cpu_only
def test_qwen3_mixed_video_timestamps_use_explicit_source_indices() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    source = {"total_num_frames": 120, "fps": 10.0, "frames_indices": [5, 15, 60, 90, 100]}
    video = VideoData(np.zeros((5, 32, 32, 3), dtype=np.uint8), {"fps": 30.0})
    full = np.zeros((20, 32, 32, 3), dtype=np.uint8)
    records = [source, {"total_num_frames": 20, "fps": 10.0}]
    options = {
        "videos_kwargs": {"video_metadata": copy.deepcopy(records), "do_resize": False},
        "num_frames": 3,
    }
    tokenizer = processor.processor.tokenizer
    with patch.object(type(tokenizer), "__call__", wraps=tokenizer.__call__) as tokenize:
        result = processor._preprocess(
            "<|vision_start|><|video_pad|><|vision_end|>" * 2, {"video": [video, full]}, options
        )
    assert result.video_grid_thw[:, 0].tolist() == [3, 2]
    (prompt,) = tokenize.call_args.args[0]
    assert re.findall(r"<([\d.]+) seconds>", prompt) == ["1.0", "7.5", "10.0", "0.5", "1.9"]
    assert options["videos_kwargs"]["video_metadata"] == records


@pytest.mark.cpu_only
def test_qwen_invalid_video_metadata_is_request_local() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen2.5")
    process = create_input_processor_with_hash(processor)
    video = VideoData(np.zeros((8, 32, 32, 3), dtype=np.uint8), {"fps": 4, "total_num_frames": 8})
    request = {
        "prompt": "<|vision_start|><|video_pad|><|vision_end|>",
        "multi_modal_data": {"video": [video]},
    }
    with pytest.raises(ValueError, match="frame indices"):
        process(
            {**request, "mm_processor_kwargs": {"video_metadata": {"frames_indices": [0]}}},
            SamplingParams(),
        )
    _, extra = process(request, SamplingParams())
    assert extra["multimodal_input"].multimodal_hashes
    ids, extra = process(
        {**request, "mm_processor_kwargs": {"do_sample_frames": True, "fps": 2}}, SamplingParams()
    )
    assert extra["multimodal_data"]["video"]["video_grid_thw"][0, 0].item() == 2
    assert list(extra["multimodal_input"].multimodal_lengths) == [
        ids.count(processor.config.video_token_id)
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2.5", "qwen3"])
@pytest.mark.parametrize(
    "image_kind,video_kind",
    [
        ("pil", "uint8"),
        ("tensor", "uint8"),
        ("tensor_with_options", "uint8"),
        ("scaled_array", "tensor"),
        ("tensor", "scaled_array"),
    ],
)
def test_qwen_mixed_media_rescale(model, image_kind, video_kind):
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor(model)
    frames = np.random.default_rng(42).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    image = Image.fromarray(frames[0])
    video = frames
    options = {}
    reference = {}
    if image_kind != "pil":
        image = frames[0].astype(np.float32) / 255
        if image_kind != "scaled_array":
            image = torch.from_numpy(image).permute(2, 0, 1)
        reference["images_kwargs"] = {"do_rescale": False}
    if image_kind == "tensor_with_options":
        options = {"images_kwargs": {"do_normalize": False}}
        reference["images_kwargs"]["do_normalize"] = False
    if video_kind != "uint8":
        video = frames.astype(np.float32) / 255
        if video_kind == "tensor":
            video = [torch.from_numpy(frame).permute(2, 0, 1) for frame in video]
        reference = {"do_rescale": False}
    metadata = {"total_num_frames": 4, "fps": 2.0, "duration": 2.0, "frames_indices": [0, 1, 2, 3]}
    if model == "qwen3":
        reference["video_metadata"] = [dict(metadata)]
    prompt = (
        "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|>"
    )
    actual = processor._preprocess(
        prompt, {"image": [image], "video": [VideoData(video, metadata)]}, options
    )
    expected = processor.processor(
        text=[prompt],
        images=[image],
        videos=[video],
        padding=True,
        return_tensors="pt",
        **reference,
    )
    for key in (
        "pixel_values",
        "pixel_values_videos",
        "input_ids",
        "image_grid_thw",
        "video_grid_thw",
    ):
        assert torch.equal(actual[key], expected[key])


@pytest.mark.cpu_only
@pytest.mark.parametrize("dark_image_first", [True, False])
def test_qwen_raw_float_array_batch_rescale(dark_image_first):
    processor = _make_qwen_media_processor("qwen2.5")
    dark = np.full((64, 64, 3), 0.5, dtype=np.float32)
    bright = np.full_like(dark, 128)
    images = [dark, bright] if dark_image_first else [bright, dark]
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    batch = processor._preprocess(marker * 2, {"image": images}, {})
    singles = [processor._preprocess(marker, {"image": [image]}, {}) for image in images]
    for key in ("pixel_values", "image_grid_thw"):
        assert torch.equal(batch[key], torch.cat([single[key] for single in singles]))


@pytest.mark.cpu_only
def test_qwen_uint8_tensor_is_rescaled_like_pil() -> None:
    processor = _make_qwen_media_processor("qwen2.5")
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    images = [Image.fromarray(pixels), torch.from_numpy(pixels).permute(2, 0, 1)]
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    pil, tensor = processor._preprocess(marker * 2, {"image": images}, {})["pixel_values"].chunk(2)
    assert torch.equal(pil, tensor)


@pytest.mark.cpu_only
def test_qwen3vl_image_digest_is_the_same_on_device_and_host() -> None:
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen3")
    processor._dtype = torch.bfloat16
    hf_processor: Any = processor.processor
    for field, token in (
        ("image_token_id", "<|image_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, field, hf_processor.tokenizer.convert_tokens_to_ids(token))
    process = create_input_processor_with_hash(processor)
    request = {
        "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
        "multi_modal_data": {"image": [Image.new("RGB", (64, 64), (10, 20, 30))]},
    }
    # Request kwargs make the host normalize the pixels.
    host_request = {**request, "mm_processor_kwargs": {"do_convert_rgb": True}}
    digests, host_digests = {}, {}
    for device_normalize in (False, True):
        processor._vision_gpu_normalize = device_normalize
        processor._processor_fingerprint = None
        _, extra = process(request, SamplingParams())
        assert ("vision_normalization" in extra["multimodal_data"]["image"]) is device_normalize
        digests[device_normalize] = extra["multimodal_input"].multimodal_hashes
        _, extra = process(host_request, SamplingParams())
        assert "vision_normalization" not in extra["multimodal_data"]["image"]
        host_digests[device_normalize] = extra["multimodal_input"].multimodal_hashes
    # The device applies the processor's own normalization, so the encoder
    # input and the key are the same wherever the pixels are normalized.
    assert digests[False] == digests[True]
    assert host_digests[False] == host_digests[True]
    # The request kwargs are part of the key.
    assert host_digests[True] != digests[True]
    # An empty list of another modality has no item settings to read.
    from tensorrt_llm.inputs.multimodal_data import MultimodalHasher

    media = {**request["multi_modal_data"], "video": []}
    scopes = MultimodalHasher.item_scopes(processor, {"multi_modal_data": media}, (("image", 0),))
    assert list(scopes) == [("image", 0)]


@pytest.mark.cpu_only
def test_qwen3vl_image_strings_match_the_decoded_image() -> None:
    import base64
    from io import BytesIO

    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen3")
    processor._dtype = torch.bfloat16
    hf_processor: Any = processor.processor
    for field, token in (
        ("image_token_id", "<|image_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, field, hf_processor.tokenizer.convert_tokens_to_ids(token))
    process = create_input_processor_with_hash(processor)
    image = Image.fromarray(np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    png = BytesIO()
    image.save(png, format="PNG")
    encoded = base64.b64encode(png.getvalue()).decode()

    def patches_and_digest(source):
        _, extra = process(
            {
                "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
                "multi_modal_data": {"image": [source]},
            },
            SamplingParams(),
        )
        pixels = extra["multimodal_data"]["image"]["pixel_values"]
        return pixels.float().tolist(), extra["multimodal_input"].multimodal_hashes

    pixels, pixel_digest = patches_and_digest(image)
    # The encoded forms give the pixels of the decoded image. They are
    # identified by their bytes, the decoded image by its pixels.
    expected = patches_and_digest(png.getvalue())
    assert expected[0] == pixels and expected[1] != pixel_digest
    # A data URL, one with a media type parameter, and the bare base64 string.
    for prefix in ("data:image/png;base64,", "data:image/png;name=a.png;base64,", ""):
        assert patches_and_digest(prefix + encoded) == expected
    # A bare base64 string may be wrapped into lines.
    assert patches_and_digest(encoded[:76] + "\n" + encoded[76:] + "\n") == expected
    # A data URL whose extra part is no `name=value` parameter is still refused.
    with pytest.raises(NotImplementedError, match="Only base64 data URLs"):
        patches_and_digest("data:image/png;garbage;base64," + encoded)
    # A string that is neither a file nor base64 image data keeps the file error.
    for name in ("missing.png", "abcd"):
        with pytest.raises(ValueError, match="file could not be read"):
            patches_and_digest(name)


@pytest.mark.cpu_only
def test_qwen3vl_image_batch_array_is_keyed_per_image() -> None:
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen3")
    processor._dtype = torch.bfloat16
    hf_processor: Any = processor.processor
    for field, token in (
        ("image_token_id", "<|image_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, field, hf_processor.tokenizer.convert_tokens_to_ids(token))
    process = create_input_processor_with_hash(processor)
    batch = torch.from_numpy(
        np.random.default_rng(3).integers(0, 256, (2, 3, 64, 96), dtype=np.uint8)
    )

    def tokens_and_items(images, count=2):
        ids, extra = process(
            {
                "prompt": "<|vision_start|><|image_pad|><|vision_end|>" * count,
                "multi_modal_data": {"image": images},
                "mm_processor_kwargs": {"do_rescale": True},
            },
            SamplingParams(),
        )
        items = extra["multimodal_input"]
        return (
            torch.as_tensor(ids).tolist(),
            items.multimodal_hashes,
            items.multimodal_positions,
            items.multimodal_lengths,
        )

    expected = tokens_and_items(list(batch))
    digests = [tokens_and_items([image], count=1)[1][0] for image in batch]
    assert expected[1] == digests and digests[0] != digests[1]
    # Hugging Face reads a 4-D array as a batch of images, alone or in a list.
    for images in (batch, [batch]):
        assert tokens_and_items(images) == expected


@pytest.mark.cpu_only
def test_qwen3vl_request_is_the_same_with_the_preprocessor_cache_on_and_off() -> None:
    from typing import Literal

    from utils.mm_preprocessor_cache import _loaded, _plain

    from tensorrt_llm.inputs.mm_preprocessor_cache import MMPreprocessorCache
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import (
        _InputProcessorCallable,
        create_input_processor_with_hash,
    )

    processor = _make_qwen_media_processor("qwen3")
    processor._dtype = torch.bfloat16

    def outcome(process: _InputProcessorCallable, request: dict) -> object:
        try:
            return _plain(process(request, SamplingParams()))
        except (ValueError, IndexError, TypeError) as error:
            return type(error)

    @dataclass
    class Case:
        prompt: str
        media: dict
        extra: dict
        result: Literal["accepted", "refused", "before_step"] = "accepted"
        independent: bool = True
        entry_bytes: int | None = None

    a, b, c, thin = (
        _loaded(11, 64, 64),
        _loaded(12, 64, 96),
        _loaded(13, 128, 64),
        _loaded(14, 3, 64),
    )
    clip = VideoData(
        list(torch.rand(4, 3, 64, 64, generator=torch.Generator().manual_seed(5))),
        {"total_num_frames": 4, "fps": 2.0, "duration": 2.0, "frames_indices": [0, 1, 2, 3]},
    )
    frame = "<|vision_start|><|image_pad|><|vision_end|>"
    cases = [
        # The first entry holds 16 patches in the model dtype and one grid.
        Case(frame, {"image": [a]}, {}, entry_bytes=16 * 1536 * 2 + 3 * 8),
        Case("see " + frame + " and " + frame + frame + " then", {"image": [a, b, c]}, {}),
        # Repeated images, with and without a UUID.
        Case(
            frame * 4,
            {"image": [b, a, b, b]},
            {"multi_modal_uuids": {"image": ["u", None, "", "u"]}},
        ),
        # A side that reads as a channel count puts the whole request in the digest.
        Case(frame * 2, {"image": [thin, a]}, {}, independent=False),
        Case(
            frame * 2,
            {"image": [_loaded(15, 3, 64, format="np"), _loaded(16, 64, 64, format="np")]},
            {},
            independent=False,
        ),
        # Options of the request, and a video that disables device normalization for all images.
        Case(
            frame * 2,
            {"image": [a, b]},
            {"mm_processor_kwargs": {"min_pixels": 16 * 16, "max_pixels": 32 * 32}},
        ),
        Case(frame * 2, {"image": [a, b]}, {"mm_processor_kwargs": {"do_rescale": False}}),
        Case(
            frame * 2 + "<|vision_start|><|video_pad|><|vision_end|>",
            {"image": [a, b], "video": [clip]},
            {},
            independent=False,
        ),
        # The cut falls inside the run of the second image.
        Case(
            frame * 2,
            {"image": [a, b]},
            {"mm_processor_kwargs": {"truncation": True, "max_length": 8}},
            result="refused",
        ),
        # Text that the processor rewrites, and prompts that do not fit the images.
        Case(frame + "<|placeholder|>", {"image": [a]}, {}, result="refused"),
        Case(frame * 3, {"image": [a, b]}, {}, result="refused"),
        Case(frame, {"image": [a, b]}, {}, result="refused"),
        Case("<|image_pad|>", {"image": [a]}, {}, result="refused"),
        Case(
            frame,
            {"image": [a]},
            {"mm_processor_kwargs": {"padding": "max_length", "max_length": 64}},
            result="before_step",
        ),
    ]
    uncached = create_input_processor_with_hash(processor)

    def cached() -> tuple:
        cache = MMPreprocessorCache(1 << 24)
        return cache, create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)

    # One cache for all requests: an image meets the items that other options left there.
    cache, process = cached()
    for device_normalize in (False, True):
        processor._vision_gpu_normalize = device_normalize
        for case in cases:
            prompt, media, extra = case.prompt, case.media, case.extra
            request = {"prompt": prompt, "multi_modal_data": media, **extra}
            expected = outcome(uncached, request)
            before = cache.stats()
            # New, through one call of the image step, or cached, the images
            # give the request, or the error, of the step without the cache.
            assert outcome(process, request) == expected, prompt
            assert outcome(process, request) == expected, prompt
            lookups, hits = (cache.stats()[name] - before[name] for name in ("lookups", "hits"))
            if case.result == "before_step":
                assert expected is TypeError and lookups == 0, prompt
                continue
            assert isinstance(expected, list) == (case.result == "accepted"), prompt
            # The second request finds every item of the first.
            assert lookups > 0 and hits >= lookups / 2, prompt
            if case.entry_bytes is not None and not device_normalize:
                assert cache.stats()["bytes"] == cache._ENTRY_OVERHEAD_BYTES + case.entry_bytes
            # Alone equals together, which is what overriding the hook promises:
            # with every image, or every second one, preprocessed by a request
            # of its own, the request is the same.
            images, uuids = media["image"], extra.get("multi_modal_uuids", {}).get("image")
            for stride in (1, 2):
                alone_cache, alone = cached()
                for position in range(0, len(images), stride):
                    single = {**request, "prompt": frame}
                    single["multi_modal_data"] = {"image": [images[position]]}
                    if uuids:
                        single["multi_modal_uuids"] = {"image": [uuids[position]]}
                    outcome(alone, single)
                seeded = alone_cache.stats()
                assert outcome(alone, request) == expected, (prompt, stride)
                if case.result == "accepted" and case.independent:
                    # The request took those images from the cache.
                    hits = alone_cache.stats()["hits"] - seeded["hits"]
                    assert hits == seeded["entries"] > 0, (prompt, extra, stride)


@pytest.mark.cpu_only
def test_qwen3vl_video_digest_includes_resolved_rescale() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen3")
    processor._dtype = torch.bfloat16
    hf_processor: Any = processor.processor
    for field, token in (
        ("video_token_id", "<|video_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, field, hf_processor.tokenizer.convert_tokens_to_ids(token))
    hf_processor.video_processor.image_mean = [0.5] * 3
    hf_processor.video_processor.image_std = [0.5] * 3
    hf_processor.video_processor.size = {"shortest_edge": 4096, "longest_edge": 25165824}
    process = create_input_processor_with_hash(processor)
    rng = np.random.default_rng(1201)
    normalized = rng.random((64, 64, 3), dtype=np.float32)
    raw = rng.integers(0, 255, (96, 64, 3), dtype=np.uint8).astype(np.float32)
    metadata = {"fps": 2, "duration": 2, "total_num_frames": 4, "frames_indices": list(range(4))}
    videos = [
        VideoData(np.stack([np.roll(image, f, axis=0) for f in range(4)]), metadata)
        for image in (normalized, raw)
    ]

    def first_clip(clips):
        _, extra = process(
            {
                "prompt": "<|vision_start|><|video_pad|><|vision_end|>" * len(clips),
                "multi_modal_data": {"video": clips},
                "mm_processor_kwargs": {"do_sample_frames": False},
            },
            SamplingParams(),
        )
        data = extra["multimodal_data"]["video"]
        grid = data["video_grid_thw"][0]
        return (
            grid,
            data["pixel_values_videos"][: grid.prod()],
            extra["multimodal_input"].multimodal_hashes[0],
        )

    solo_grid, solo_pixels, solo_digest = first_clip(videos[:1])
    paired_grid, paired_pixels, paired_digest = first_clip(videos)
    assert torch.equal(solo_grid, paired_grid)
    assert torch.count_nonzero(solo_pixels != paired_pixels) == 49_120
    assert solo_digest != paired_digest


@pytest.mark.cpu_only
def test_qwen3vl_video_digest_includes_sampled_frames() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen3")
    processor._dtype = torch.bfloat16
    hf_processor: Any = processor.processor
    for field, token in (
        ("video_token_id", "<|video_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, field, hf_processor.tokenizer.convert_tokens_to_ids(token))
    process = create_input_processor_with_hash(processor)
    rng = np.random.default_rng(1209)

    def clip(count, duration):
        frames = rng.integers(0, 256, (count, 64, 64, 3), dtype=np.uint8)
        metadata = {"fps": 30.0, "duration": duration, "frames_indices": list(range(count))}
        return VideoData(frames, metadata)

    def first_clip(clips, **kwargs):
        _, extra = process(
            {
                "prompt": "<|vision_start|><|video_pad|><|vision_end|>" * len(clips),
                "multi_modal_data": {"video": clips},
                "mm_processor_kwargs": kwargs,
            },
            SamplingParams(),
        )
        data = extra["multimodal_data"]["video"]
        grid = data["video_grid_thw"][0]
        return (
            grid,
            data["pixel_values_videos"][: grid.prod()],
            extra["multimodal_input"].multimodal_hashes[0],
        )

    video, short, exact = clip(20, 0.7), clip(8, 1.0), clip(4, 0.14)
    solo_grid, solo_pixels, solo_digest = first_clip([video], fps=29)
    # A neighboring clip cannot change the frame plan of the first clip.
    for neighbor in (exact, short):
        grid, pixels, digest = first_clip([video, neighbor], fps=29)
        assert torch.equal(grid, solo_grid)
        assert torch.equal(pixels, solo_pixels) and digest == solo_digest
    # A different frame rate changes the frames and the key of this clip.
    _, pixels, digest = first_clip([video], fps=15)
    assert not torch.equal(pixels, solo_pixels)
    assert digest != solo_digest
    nested = {"fps": 29, "videos_kwargs": {"do_rescale": True}}
    _, solo_pixels, solo_digest = first_clip([video], **nested)
    _, pixels, digest = first_clip([video, short], **nested)
    assert torch.equal(pixels, solo_pixels) and digest == solo_digest
    # A frame count keeps all 20 frames, sampled or not, under one key.
    _, solo_pixels, solo_digest = first_clip([video], num_frames=20)
    _, pixels, digest = first_clip([video, short], num_frames=20)
    assert torch.equal(pixels, solo_pixels) and digest == solo_digest
    rejected = {"num_frames": 4, "fps": 2, "videos_kwargs": {"do_rescale": True}}
    with pytest.raises(ValueError, match="Specify only one of fps and num_frames"):
        first_clip([video], **rejected)


@pytest.mark.cpu_only
def test_qwen2_5_clip_is_keyed_by_the_metadata_of_its_slot() -> None:
    from tensorrt_llm.inputs.multimodal_data import MultimodalHasher, VideoData

    processor = _make_qwen_media_processor("qwen2.5")
    frames = np.random.default_rng(1210).integers(0, 256, (8, 64, 64, 3), dtype=np.uint8)
    clips = [VideoData(frames, {"fps": 2})] * 3
    refs = [("video", slot) for slot in range(len(clips))]
    prompt = "<|vision_start|><|video_pad|><|vision_end|>" * len(clips)
    # At 2 fps the frame planner keeps all 8 frames of a slow clip and 4 of a fast one.
    slow, fast = {"total_num_frames": 8, "fps": 2}, {"total_num_frames": 8, "fps": 4}
    reordered = {"fps": 2, "total_num_frames": 8}
    sampling = {"do_sample_frames": True, "fps": 2}

    def keys(options, expected_grid_t=None):
        if expected_grid_t is not None:
            processed = processor._preprocess(prompt, {"video": clips}, copy.deepcopy(options))
            assert processed["video_grid_thw"][:, 0].tolist() == expected_grid_t
        inputs = {"multi_modal_data": {"video": clips}, "mm_processor_kwargs": options}
        scopes = MultimodalHasher.item_scopes(processor, inputs, refs)
        return [scopes[ref] for ref in refs]

    def request(metadata, nested):
        values = {**sampling, "video_metadata": metadata}
        return {"videos_kwargs": values} if nested else values

    for nested in (True, False):
        # Equal metadata gives one key in every slot, in any key order.
        first, second, third = keys(request([slow, fast, reordered], nested), [4, 2, 4])
        assert first == third != second
        # A list of lists is flattened.
        first, second, third = keys(request([[slow], [fast, reordered]], nested), [4, 2, 4])
        assert first == third != second
        with pytest.raises(ValueError, match="1 records for 3 videos"):
            processor._preprocess(prompt, {"video": clips}, request(slow, nested))
    # Without a metadata override the clip has one key in every slot.
    first, second, third = keys({})
    assert first == second == third
    marker = {**sampling, "video_metadata": "__empty__"}
    duplicate = {"video_metadata": [slow, slow, fast], "videos_kwargs": marker}
    with pytest.raises(ValueError, match="video_metadata was specified both directly"):
        processor._preprocess(prompt, {"video": clips}, duplicate)
    # A NumPy number computes in its own precision: its slot is not shared.
    typed = {"total_num_frames": 8, "fps": np.float32(2)}
    first, second, third = keys(request([typed, typed, slow], nested=False))
    assert len({first, second, third}) == 3
    # The frame planner supplies each record, even when the processor has default metadata.
    hf_processor: Any = processor.processor
    hf_processor.video_processor.video_metadata = [slow, fast, slow]
    first, second, third = keys(dict(sampling), [4, 4, 4])
    assert first == second == third
    options = {"video_metadata": [slow] * 3, "videos_kwargs": dict(sampling)}
    first, second, third = keys(options, [4, 4, 4])
    assert first == second == third


@pytest.mark.cpu_only
def test_exaone4_5_image_input_gets_pixels_and_identity() -> None:
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    # The Qwen2.5-VL HF processor stands in for the EXAONE 4.5 one, which
    # transformers ships from 5.8.
    processor = _make_qwen_media_processor("exaone4_5")
    hf_processor: Any = processor.processor
    for field, token in (
        ("image_token_id", "<|image_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, field, hf_processor.tokenizer.convert_tokens_to_ids(token))
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    _, extra = create_input_processor_with_hash(processor)(
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
            "multi_modal_data": {"image": [Image.fromarray(pixels)]},
        },
        SamplingParams(),
    )
    image = extra["multimodal_data"]["image"]
    assert image["pixel_values"].shape == (16, 1536)
    assert image["image_grid_thw"].tolist() == [[1, 4, 4]]
    placed = extra["multimodal_input"]
    assert (placed.multimodal_positions, placed.multimodal_lengths) == ([1], [4])
    assert len(placed.multimodal_hashes) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2.5", "qwen3"])
@pytest.mark.parametrize(
    "sizes",
    [
        [(1920, 1080)],
        [(1080, 1920)],
        [(1280, 720)],
        [(1000, 1000)],
        # Two images with the same row count but swapped h and w. A grid used
        # for the wrong image passes the row check; only the positions show it.
        [(1920, 1080), (1080, 1920)],
        [(1080, 1920), (1920, 1080)],
    ],
    ids=[
        "1920x1080",
        "1080x1920",
        "1280x720",
        "1000x1000",
        "1920x1080+1080x1920",
        "1080x1920+1920x1080",
    ],
)
def test_qwen_vl_embeddings_with_image_grid_match_processor_path(model, sizes):
    """Embeddings + image_grid_thw give the same ids and mRoPE as raw images."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    processor, width = _make_qwen_vl_embedding_processor(model, [])
    special_ids = {"<|vision_start|>": 11, "<|image_pad|>": 12, "<|vision_end|>": 13}

    def tokenize(text: str, return_tensors: Optional[str] = None) -> SimpleNamespace:
        # "Describe" -> 7, special tokens by id, "this image." -> 8.
        pieces = re.findall(r"<\|[a-z_]+\|>|[^<]+", text)
        ids = [special_ids.get(piece, 7 if piece == "Describe" else 8) for piece in pieces]
        return SimpleNamespace(input_ids=torch.tensor([ids]))

    processor.tokenizer.side_effect = tokenize
    prompt = "Describe" + "<|vision_start|><|image_pad|><|vision_end|>" * len(sizes) + "this image."
    # The image processor settings of the Qwen2.5-VL and Qwen3-VL checkpoints.
    image_processor = Qwen2VLImageProcessor(
        patch_size=14 if model == "qwen2.5" else 16,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 3136, "longest_edge": 12845056}
        if model == "qwen2.5"
        else {"shortest_edge": 65536, "longest_edge": 16777216},
    )
    images = [Image.new("RGB", size) for size in sizes]
    image_inputs = image_processor(images=images, return_tensors="pt")
    grids = image_inputs["image_grid_thw"]
    rows = [int(grid.prod()) // 4 for grid in grids]

    def hf_processor_outputs(text, mm_data, mm_processor_kwargs):
        # Like the HF processor: one image token per merged patch.
        ids = [7]
        for image_rows in rows:
            ids += [11] + [12] * image_rows + [13]
        ids.append(8)
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "pixel_values": image_inputs["pixel_values"],
            "image_grid_thw": grids,
        }

    processor._preprocess = hf_processor_outputs
    ref_ids, ref = processor.call_with_text_prompt(
        {"prompt": prompt, "multi_modal_data": {"image": images}},
        SamplingParams(),
    )

    def attach(image_grids):
        items = [
            {"mm_embeddings": torch.zeros(image_rows, width), "image_grid_thw": grid}
            for image_rows, grid in zip(rows, image_grids)
        ]
        return processor.attach_multimodal_embeddings(
            {"prompt": prompt}, {"image": items}, SamplingParams()
        )

    ids, extra = attach(grids)

    assert ids == ref_ids
    assert sum(extra["multimodal_input"].multimodal_lengths) == ids.count(
        processor.config.image_token_id
    )
    assert not extra["multimodal_data"].get("special_token_offsets")
    ref_mrope = ref["multimodal_data"]["mrope_config"]
    mrope = extra["multimodal_data"]["mrope_config"]
    torch.testing.assert_close(mrope["mrope_position_ids"], ref_mrope["mrope_position_ids"])
    torch.testing.assert_close(mrope["mrope_position_deltas"], ref_mrope["mrope_position_deltas"])
    if len(sizes) > 1:
        # Negative control: swapped grids also pass the row check, but give
        # other positions. So this test fails if an image gets the wrong grid.
        _, swapped = attach(grids.flip(0))
        assert not torch.equal(
            swapped["multimodal_data"]["mrope_config"]["mrope_position_ids"],
            ref_mrope["mrope_position_ids"],
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "clock,seconds",
    [
        # A complete clip of a 0.5 fps source gives each temporal patch 4 s, so time is scaled.
        ({"total_num_frames": 4, "fps": 0.5, "frames_indices": [0, 1, 2, 3]}, 4.0),
        # Both groups show one source instant: zero seconds per grid.
        ({"total_num_frames": 300, "fps": 30.0, "frames_indices": [0, 0, 0, 0]}, 0.0),
    ],
    ids=["complete", "one-instant"],
)
def test_qwen2_5_image_and_video_embeddings_match_processor_path(
    clock: dict, seconds: float
) -> None:
    """An image then a video in one Qwen2.5-VL prompt match the raw-media ids and mRoPE."""
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen2.5")
    tokenizer = processor.processor.tokenizer
    processor._tokenizer = tokenizer
    for key, token in (
        ("image_token_id", "<|image_pad|>"),
        ("video_token_id", "<|video_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"),
        ("vision_end_token_id", "<|vision_end|>"),
    ):
        setattr(processor.config, key, tokenizer.convert_tokens_to_ids(token))
    frames = np.random.default_rng(0).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    prompt = (
        "<|vision_start|><|image_pad|><|vision_end|>x<|vision_start|><|video_pad|><|vision_end|>"
    )
    # The clock comes from the source: fps in mm_processor_kwargs selects frames instead.
    media = {"image": [Image.fromarray(frames[0])], "video": [VideoData(frames, clock)]}
    options = {}
    hf = processor._preprocess(prompt, media, options)
    ref_ids, ref = processor.call_with_text_prompt(
        {"prompt": prompt, "multi_modal_data": media, "mm_processor_kwargs": options},
        SamplingParams(),
    )
    width = processor.config.text_config.hidden_size
    image_grid, video_grid = hf["image_grid_thw"][0], hf["video_grid_thw"][0]
    second_per_grid = float(hf["second_per_grid_ts"][0])
    assert second_per_grid == pytest.approx(seconds)
    ids, extra = processor.attach_multimodal_embeddings(
        {"prompt": prompt},
        {
            "image": [
                {
                    "mm_embeddings": torch.zeros(int(image_grid.prod()) // 4, width),
                    "image_grid_thw": image_grid,
                }
            ],
            "video": [
                {
                    "mm_embeddings": torch.zeros(int(video_grid.prod()) // 4, width),
                    "video_grid_thw": video_grid,
                    "second_per_grid_ts": second_per_grid,
                }
            ],
        },
        SamplingParams(),
    )

    assert ids == ref_ids
    ref_mrope = ref["multimodal_data"]["mrope_config"]
    mrope = extra["multimodal_data"]["mrope_config"]
    torch.testing.assert_close(mrope["mrope_position_ids"], ref_mrope["mrope_position_ids"])
    torch.testing.assert_close(mrope["mrope_position_deltas"], ref_mrope["mrope_position_deltas"])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "make,error",
    [
        (lambda shape: torch.full(shape, float("nan"), dtype=torch.float16), "finite"),
        (lambda shape: torch.full(shape, float("inf")), "finite"),
        (lambda shape: torch.ones(shape, dtype=torch.float64), "dtype"),
        (
            lambda shape: torch.full(shape, -_MAX_EMBEDDING_MAGNITUDE * 1.01, dtype=torch.bfloat16),
            "magnitude",
        ),
        (
            lambda shape: torch.full(shape, torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16),
            "magnitude",
        ),
        (lambda shape: torch.ones(shape).to_sparse(), "dense tensor"),
        # Reaches the processor's own shape check.
        (lambda shape: torch.ones(0, shape[1]), "non-empty"),
        # An undecoded payload given as the modality's whole value.
        (lambda shape: "AAAA", "tensor or a sequence of items"),
    ],
    ids=[
        "nan",
        "inf",
        "float64",
        "below-minimum",
        "bf16-maximum",
        "sparse",
        "empty",
        "string",
    ],
)
def test_invalid_embedding_raises_value_error(
    make: Callable[[tuple[int, int]], object], error: str
) -> None:
    processor, width = _make_qwen_vl_embedding_processor("qwen3", [11, 12, 13])

    def attach(embedding: object) -> tuple:
        items = embedding
        if isinstance(embedding, torch.Tensor):
            items = [{"mm_embeddings": embedding, "image_grid_thw": [1, 2, 2]}]
        return processor.attach_multimodal_embeddings(
            {"prompt": "<|vision_start|><|image_pad|><|vision_end|>Describe."},
            {"image": items},
            SamplingParams(),
        )

    with pytest.raises(ValueError, match=error):
        attach(make((1, width)))
    good = torch.arange(2 * width, dtype=torch.float32)[::2].unsqueeze(0)
    good[0, 0] = _MAX_EMBEDDING_MAGNITUDE
    good[0, 1] = -_MAX_EMBEDDING_MAGNITUDE
    good.requires_grad_()
    ids, extra = attach(good)
    assert ids == [11, 12, 13]
    (accepted,) = extra["multimodal_data"]["multimodal_embedding"]
    assert not accepted.requires_grad
    torch.testing.assert_close(accepted, good.detach())


@pytest.mark.cpu_only
def test_llm_preprocess_large_qwen3vl_embedding_and_its_slice() -> None:
    processor, _ = _make_qwen_vl_embedding_processor("qwen3", [11, 12, 13])
    processor.config.text_config.hidden_size = QWEN3_VL_8B_CONFIG["text_config"]["hidden_size"]
    indexes = QWEN3_VL_8B_CONFIG["vision_config"]["deepstack_visual_indexes"]
    processor.config.vision_config.deepstack_visual_indexes = indexes
    width = processor.config.text_config.hidden_size * (1 + len(indexes))
    embedding = torch.ones(80 * 81, width, dtype=torch.bfloat16)
    assert embedding.nbytes > 200 * 1024**2
    llm = object.__new__(LLM)
    llm.shutdown = MagicMock()
    llm._prepare_sampling_params = MagicMock(return_value=SamplingParams())
    llm._hf_model_config = processor.config
    llm.input_processor = processor

    def preprocess(features: torch.Tensor, grid: list[int]) -> torch.Tensor:
        inputs = {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|>Describe.",
            "multi_modal_embeddings": {
                "image": [{"mm_embeddings": features, "image_grid_thw": grid}]
            },
        }
        # Request preparation can be checked before allocating a process-shared segment.
        with patch.object(MultimodalParams, "to_handle"):
            prepared = llm.preprocess(inputs)
        assert prepared.prompt_token_ids == [11, *([12] * len(features)), 13]
        (accepted,) = prepared.multimodal_params.multimodal_data["multimodal_embedding"]
        return accepted

    assert preprocess(embedding, [1, 160, 162]).shape == embedding.shape
    transposed = torch.linspace(-1, 1, 4 * width).view(2, width, 2)[1].T
    for view, grid in [(embedding[-1:], [1, 2, 2]), (transposed, [1, 2, 4])]:
        part = preprocess(view, grid)
        torch.testing.assert_close(part, view)
        assert part.is_contiguous()
        assert part.untyped_storage().nbytes() == part.nbytes


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "uuids, expected",
    [
        ({"image": ["photo"]}, [None, "photo"]),
        (["clip", "photo"], None),
        ({"video": [7], "image": ["photo"]}, [None, "photo"]),
    ],
)
def test_qwen_vl_prefill_keeps_local_uuids_and_encoder_hashes(
    uuids: dict | list, expected: list[str | None] | None
) -> None:
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    llm = object.__new__(BaseLLM)
    llm.input_processor, width = _make_qwen_vl_embedding_processor(
        "qwen3", [11, 14, 13, 11, 12, 13]
    )
    llm._hf_model_config = llm.input_processor.config
    handoff = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=[{"tensor_size": [n, width]} for n in (2, 4)],
        multimodal_hashes=[[1] * 8, [2] * 8],
    )
    inputs = {"prompt": "video then image", "multi_modal_uuids": uuids}
    _, _, params, _ = llm._preprocess(inputs, SamplingParams(), handoff)
    assert params.multimodal_input.multimodal_hashes == handoff.multimodal_hashes
    assert params.multimodal_input.multimodal_uuids == expected


def _make_prepared_llm() -> BaseLLM:
    llm = object.__new__(BaseLLM)
    llm.shutdown = MagicMock()
    llm._encode_only = False
    llm._executor = MagicMock()
    llm._executor.is_shutdown.return_value = False
    llm._prepare_sampling_params = MagicMock(return_value=SamplingParams(max_tokens=1))
    llm._check_arguments = MagicMock()
    llm._tokenizer = llm._post_processor_hook = None
    llm.args = SimpleNamespace(backend="pytorch", mm_encoder_only=False, return_perf_metrics=False)
    return llm


@pytest.mark.cpu_only
@pytest.mark.parametrize("with_layout, hashed", [(False, True), (True, True), (False, False)])
def test_qwen_vl_prefill_receives_handles_after_preprocessing(
    with_layout: bool, hashed: bool
) -> None:
    from tensorrt_llm._torch.shared_tensor import (
        SharedTensorContainer,
        _SharedTensorRebuildMethodRegistry,
    )
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    llm = _make_prepared_llm()
    llm.input_processor, width = _make_qwen_vl_embedding_processor("qwen3", [])
    llm._hf_model_config = llm.input_processor.config
    ids = [11, 12, 12, 13]
    hashes = [[1] * 8]
    positions = {
        "method_key": _SharedTensorRebuildMethodRegistry.REBUILD_CPU,
        "manager_handle": b"manager",
        "storage_handle": b"ids",
        "tensor_size": [3, 1, len(ids)],
    }
    deltas = dict(positions, storage_handle=b"deltas", tensor_size=[1, 1])
    params = MultimodalParams(
        MultimodalInput(hashes, [0], [3], multimodal_uuids=["photo"]) if hashed else None,
        {
            "image": {"pixel_values": torch.ones(1, 1)},
            "special_token_offsets": [0],
            "mrope_config": {"mrope_position_ids": positions, "mrope_position_deltas": deltas},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0)], output_embedding_lengths=[2]
            ),
        },
    )
    layout = llm.input_processor.get_disagg_prefill_inputs(ids, params) if with_layout else None
    handles = [{"tensor_size": [2, width]}]
    handoff = DisaggregatedParams(
        request_type="context_only",
        multimodal_embedding_handles=handles,
        multimodal_hashes=hashes if with_layout else None,
        mrope_position_ids_handle=positions.copy(),
        mrope_position_deltas_handle=deltas.copy(),
        multimodal_input_layout=layout,
    )
    with patch.object(SharedTensorContainer, "release_dict") as release:
        llm.generate_async(PreprocessedInputs(ids, params), disaggregated_params=handoff)
    call = llm._executor.generate_async.call_args
    submitted = call.kwargs["multimodal_params"]
    assert call.args[0] == ids
    forwarded = call.kwargs["disaggregated_params"]
    if hashed:
        assert submitted.multimodal_input.multimodal_hashes == hashes
        assert submitted.multimodal_input.multimodal_uuids == ["photo"]
        assert forwarded.multimodal_hashes == hashes
    else:
        assert submitted.multimodal_input is None
        assert forwarded.multimodal_hashes is None
    assert submitted.embeddings is forwarded.multimodal_embedding_handles
    assert (
        submitted.multimodal_data["mrope_config"]["mrope_position_ids"]
        is forwarded.mrope_position_ids_handle
    )
    if with_layout:
        assert submitted.embeddings is handles
        release.assert_not_called()
    else:
        assert submitted is params
        release.assert_called_once_with(handles[0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2.5", "qwen3"])
@pytest.mark.parametrize("as_dict", [False, True], ids=["tensor", "dict"])
def test_qwen_vl_embeddings_without_image_grid_raise(model, as_dict):
    processor, width = _make_qwen_vl_embedding_processor(model, [7, 12, 8])
    image = torch.zeros(6, width)
    if as_dict:
        image = {"mm_embeddings": image}
    with pytest.raises(ValueError, match="requires 'image_grid_thw'"):
        processor.attach_multimodal_embeddings(
            {"prompt": "<|vision_start|><|image_pad|><|vision_end|>"},
            {"image": [image]},
            SamplingParams(),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "grid, match",
    # The last two pass a row check alone: an image has t == 1, and
    # [1, 4.9, 6.9] truncated to integers is [1, 4, 6].
    [
        ([1, 6, 6], "has 6 rows but its grid"),
        ([1, 3, 8], "multiples of the spatial merge size"),
        ([4, 6], "must have 3 entries"),
        ([2, 2, 6], "t == 1"),
        ([1, 4.9, 6.9], "must hold integers"),
    ],
)
def test_qwen_vl_embeddings_with_wrong_image_grid_raise(grid: list, match: str) -> None:
    processor, width = _make_qwen_vl_embedding_processor("qwen3", [7, 12, 8])
    with pytest.raises(ValueError, match=match):
        processor.attach_multimodal_embeddings(
            {"prompt": "<|vision_start|><|image_pad|><|vision_end|>"},
            {"image": [{"mm_embeddings": torch.zeros(6, width), "image_grid_thw": grid}]},
            SamplingParams(),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("model", ["qwen2", "exaone4_5"])
def test_qwen_vl_embeddings_on_model_without_support_raise(model):
    """A model that takes no embeddings says so; it does not ask for a grid."""
    processor, width = _make_qwen_vl_embedding_processor(model, [7, 12, 8])
    with pytest.raises(NotImplementedError, match="does not support external multimodal"):
        processor.attach_multimodal_embeddings(
            {"prompt": "p"}, {"image": [torch.zeros(6, width)]}, SamplingParams()
        )


_QWEN_VL_ENCODERS = pytest.mark.parametrize(
    "encoder_cls",
    [modeling_qwen2vl.Qwen2VisionModelBase, Qwen3VisionModelBase, Cosmos3EdgeVisionEncoder],
    ids=["qwen2.5", "qwen3", "cosmos3_edge"],
)


def _qwen_vl_item_grid_case(encoder_cls, expected=None):
    """Return one request's processed data, a stub encoder and the expected grids.

    The input processor records each item's grid in prompt order (the runner
    returns it as handle metadata), and the encoder returns rows in the same order.
    """
    # A landscape and a portrait image, so a swapped h and w shows.
    if expected is None:
        expected = [
            {"video_grid_thw": [2, 4, 4]},
            {"image_grid_thw": [1, 4, 6]},
            {"image_grid_thw": [1, 6, 4]},
        ]
    prompt = [
        token for item in expected for token in (11, 12 if "image_grid_thw" in item else 14, 13)
    ]
    model = "qwen2.5" if encoder_cls is modeling_qwen2vl.Qwen2VisionModelBase else "qwen3"
    data = {}
    for modality, pixel_key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
        grid_key = f"{modality}_grid_thw"
        grids = [item[grid_key] for item in expected if grid_key in item]
        if grids:
            # Each patch holds its item's grid, so a row shows which item it comes from.
            pixels = [
                torch.tensor(grid, dtype=torch.float32).expand(int(np.prod(grid)), 3)
                for grid in grids
            ]
            data[modality] = {pixel_key: torch.cat(pixels), grid_key: torch.tensor(grids)}
    processor, _ = _make_qwen_vl_embedding_processor(model, prompt)
    data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = processor.get_mm_item_metadata(prompt, data)
    lengths = [int(np.prod(grid)) // 4 for item in expected for grid in item.values()]

    grid_devices = []

    def vit(pixel_values, grid_thw):
        # One row per 2x2 merged patch, like the real encoder. It does not read the grid.
        grid_devices.append(grid_thw.device.type)
        return pixel_values[::4]

    # Skip the real vision tower; forward only needs the ViT call.
    encoder = encoder_cls.__new__(encoder_cls)
    torch.nn.Module.__init__(encoder)
    encoder.visual = vit
    encoder.encode_batched = vit
    return data, lengths, expected, encoder, grid_devices


def _assert_rows_hold_item_grids(embedding, lengths, expected):
    """Rows come in prompt order, like the metadata: each item's rows hold its own grid."""
    assert embedding.shape[0] == sum(lengths)
    for rows, item in zip(embedding.split(lengths), expected, strict=True):
        (grid,) = item.values()
        assert torch.equal(rows, torch.tensor(grid, dtype=rows.dtype).expand_as(rows))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "fields,hashed,error",
    [
        pytest.param(
            {MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata([])},
            False,
            r"item_refs.*LLM\.preprocess",
            id="empty-refs",
        ),
        pytest.param({}, True, r"item_refs.*LLM\.preprocess", id="hash-without-record"),
        pytest.param({}, False, None, id="unhashed-without-record"),
        pytest.param({"multimodal_embedding": [torch.zeros(1, 1)]}, True, None, id="embedding"),
        pytest.param(
            {
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("image", 1)], output_embedding_lengths=[1]
                )
            },
            False,
            "must cover each local item once",
            id="invalid-record",
        ),
        pytest.param(None, False, None, id="token-only"),
    ],
)
def test_prepared_media_requires_processor_item_metadata(fields, hashed, error):
    params = None
    if fields is not None:
        params = MultimodalParams(
            multimodal_input=MultimodalInput([[0] * 8], [0], [1]) if hashed else None,
            multimodal_data={"image": {"pixel_values": torch.ones(1, 1)}, **fields},
        )
    prepared = PreprocessedInputs([11], params)
    llm = _make_prepared_llm()

    if fields is None:
        llm._hf_model_config = None
        prepared = llm.preprocess({"prompt_token_ids": np.array([11])})
    if error:
        with pytest.raises(ValueError, match=error):
            llm.generate_async(prepared)
        llm._executor.generate_async.assert_not_called()
    else:
        llm.generate_async(prepared)
        llm._executor.generate_async.assert_called_once()
        assert llm._executor.generate_async.call_args.args[0] == [11]
        assert llm._executor.generate_async.call_args.kwargs["multimodal_params"] is params


@pytest.mark.cpu_only
@_QWEN_VL_ENCODERS
def test_qwen_vl_processor_item_grids_match_encoder_row_order(encoder_cls):
    """Each item gets its grid, in prompt order, with its embedding rows.

    A caller that caches encoder outputs passes this grid back with the
    embedding, as {"mm_embeddings": tensor, "image_grid_thw": [t, h, w]}.
    """
    data, lengths, expected, encoder, _ = _qwen_vl_item_grid_case(encoder_cls)
    assert data["multimodal_embedding_metadata"] == expected
    _assert_rows_hold_item_grids(
        torch.cat(encoder.forward([MultimodalParams(multimodal_data=data)])), lengths, expected
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "model_cls,encoder_cls,grids,expected_calls",
    [
        (
            Qwen2_5_VLModel,
            modeling_qwen2vl.Qwen2VisionModelBase,
            [
                [{"image_grid_thw": [1, 32, 64]}],
                [{"video_grid_thw": [2, 32, 64]}, {"image_grid_thw": [1, 64, 32]}],
            ],
            [4096, 4096],
        ),
        (
            Qwen2_5_VLModel,
            modeling_qwen2vl.Qwen2VisionModelBase,
            [[{"image_grid_thw": [1, 96, 64]}]],
            [6144],
        ),
        (
            Qwen3VLModel,
            Qwen3VisionModelBase,
            [
                [{"image_grid_thw": [1, 8, 12]}],
                [{"video_grid_thw": [2, 8, 8]}, {"image_grid_thw": [1, 4, 6]}],
            ],
            [248],
        ),
    ],
    ids=["qwen2.5-split", "qwen2.5-oversized-item", "qwen3-one-call"],
)
def test_qwen_vl_inline_encoder_capacity(model_cls, encoder_cls, grids, expected_calls):
    cases = [_qwen_vl_item_grid_case(encoder_cls, request) for request in grids]
    encoder = cases[0][3]
    vit = encoder.visual
    calls = []

    def record(pixel_values, grid_thw):
        calls.append(pixel_values.shape[0])
        return vit(pixel_values, grid_thw)

    encoder.visual = encoder.encode_batched = record
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.mm_encoder = encoder
    model.model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(disable_fuse_rope=True),
        multimodal_config=MultimodalConfig(encoder_scheduling_policy="DISABLED"),
        max_batch_size=8,
        extra_attrs={},
    )
    encoder.model_config = copy.deepcopy(model.model_config)
    setup_mm_encoder_attn_metadata(model, object(), 4096, None)
    if model_cls is Qwen3VLModel:
        model.mm_encoder_groups = encoder.mm_encoder_groups
        model.use_deepstack = False
        model.deepstack_num_level = 0
    model._mm_token_ids = torch.tensor([0])
    model.llm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=torch.nn.Embedding(1, 3)),
        forward=lambda inputs_embeds, **_: inputs_embeds,
    )

    def prefill(requests):
        params = []
        for data, lengths, *_ in requests:
            length = sum(lengths)
            params.append(
                MultimodalParams(
                    multimodal_data=data.copy(),
                    multimodal_runtime=MultimodalRuntimeData(
                        0, length, torch.arange(1, length + 1)
                    ),
                )
            )
        num_tokens = sum(param.multimodal_runtime.total_embeds_in_request for param in params)
        return model.forward(
            attn_metadata=SimpleNamespace(num_contexts=len(params), num_generations=0),
            input_ids=torch.zeros(num_tokens, dtype=torch.int32),
            multimodal_params=params,
        )

    _assert_rows_hold_item_grids(
        prefill(cases),
        [length for _, lengths, *_ in cases for length in lengths],
        [grid for request in grids for grid in request],
    )
    assert calls == expected_calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@_QWEN_VL_ENCODERS
def test_qwen_vl_encoder_runner_does_not_read_grid_from_gpu(encoder_cls):
    """The standalone runner moves every tensor to the GPU, grids too.

    Its forward must still return each item's grid without a device sync.
    """
    from tensorrt_llm._torch.pyexecutor.engine.runners.interface import ScheduledInputs
    from tensorrt_llm._torch.pyexecutor.engine.runners.mm_encoder import MultimodalEncoderRunner

    data, lengths, expected, encoder, grid_devices = _qwen_vl_item_grid_case(encoder_cls)
    # Like a real standalone encoder, so a forward that branches on it runs that branch.
    encoder.model_config = SimpleNamespace(mm_encoder_only=True)
    request = SimpleNamespace(
        py_multimodal_data=data,
        py_multimodal_params=MultimodalParams(multimodal_data=data),
        multimodal_lengths=None,
        get_num_tokens=lambda _: sum(lengths),
    )

    def forward(multimodal_params):
        # Any device-to-host copy, like tolist() on a CUDA tensor, raises here.
        previous_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            return encoder.forward(multimodal_params)
        finally:
            torch.cuda.set_sync_debug_mode(previous_mode)

    runner = MultimodalEncoderRunner(
        SimpleNamespace(extra_attrs={}, forward=forward),
        encoder_cache_enabled=False,
        moe_load_balancer=None,
    )
    result = runner.forward(
        ScheduledInputs(batch=SimpleNamespace(context_requests=[request])),
        resource_manager=SimpleNamespace(get_resource_manager=lambda _: None),
    )

    assert set(grid_devices) == {"cuda"}
    assert result["mm_embedding_metadata"] == [expected]
    (embedding,) = result["mm_embeddings"]
    _assert_rows_hold_item_grids(embedding.cpu(), lengths, expected)


# ---------------------------------------------------------------------------
# Accuracy tests for the fused Triton bilinear position-embedding kernel used
# by the Qwen3-VL vision tower. Mirrors vLLM's
# `tests/kernels/core/test_vit_bilinear_pos_embed.py` so the two
# implementations stay aligned.
# ---------------------------------------------------------------------------

_VIT_POS_EMBED_DTYPES = [torch.float32, torch.bfloat16]
# Qwen3-VL defaults
_VIT_POS_EMBED_NUM_GRID_PER_SIDE = 48
_VIT_POS_EMBED_SPATIAL_MERGE_SIZE = 2
_VIT_POS_EMBED_HIDDEN_DIM = 1152

_VIT_POS_EMBED_GRIDS = [
    (1, 4, 4),
    (1, 16, 16),
    (1, 32, 32),
    (1, 48, 48),
    (1, 8, 16),
    (1, 14, 20),
    (1, 32, 48),
    (1, 60, 80),
]


def _vit_pos_embed_native_reference(
    embed_weight: torch.Tensor,
    t: int,
    h: int,
    w: int,
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Eager PyTorch reference for one (t, h, w) grid — the pre-Triton
    implementation, kept here only as the test oracle for
    `_triton_pos_embed_interpolate`.
    """
    hidden_dim = embed_weight.shape[1]
    device = embed_weight.device

    h_idxs = torch.linspace(0, num_grid_per_side - 1, h, dtype=torch.float32, device=device)
    w_idxs = torch.linspace(0, num_grid_per_side - 1, w, dtype=torch.float32, device=device)

    h_floor = h_idxs.to(torch.long)
    w_floor = w_idxs.to(torch.long)
    h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
    w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

    dh = h_idxs - h_floor
    dw = w_idxs - w_floor

    dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1 - dh_grid - w01

    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    h_grid_idx = h_grid * num_grid_per_side

    indices = (h_grid_idx + w_grid).reshape(4, -1)
    weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1).to(dtype)

    embeds = embed_weight[indices]
    embeds *= weights
    combined = embeds.sum(dim=0)

    combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
    combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
    return combined.expand(t, -1, -1).reshape(-1, hidden_dim).to(dtype)


@pytest.mark.parametrize("dtype", _VIT_POS_EMBED_DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize(
    "grid_thw",
    _VIT_POS_EMBED_GRIDS,
    ids=[f"{t}x{h}x{w}" for t, h, w in _VIT_POS_EMBED_GRIDS],
)
def test_vit_pos_embed_triton_matches_native(grid_thw, dtype):
    """Triton kernel output must match the PyTorch reference within
    bf16 / fp32 ULP-level rounding."""
    t, h, w = grid_thw
    device = "cuda"

    # Scale to match the real Qwen3-VL pos_embed weight distribution
    # (std ~ 0.23). Larger scales magnify the bf16 rounding gap between
    # the two op orderings.
    torch.manual_seed(42)
    embed_weight = (
        torch.randn(
            _VIT_POS_EMBED_NUM_GRID_PER_SIDE * _VIT_POS_EMBED_NUM_GRID_PER_SIDE,
            _VIT_POS_EMBED_HIDDEN_DIM,
            device=device,
            dtype=dtype,
        )
        * 0.25
    )

    native_out = _vit_pos_embed_native_reference(
        embed_weight,
        t,
        h,
        w,
        _VIT_POS_EMBED_NUM_GRID_PER_SIDE,
        _VIT_POS_EMBED_SPATIAL_MERGE_SIZE,
        dtype,
    )
    triton_out = _triton_pos_embed_interpolate(
        embed_weight,
        t,
        h,
        w,
        _VIT_POS_EMBED_NUM_GRID_PER_SIDE,
        _VIT_POS_EMBED_SPATIAL_MERGE_SIZE,
        dtype,
    )

    assert native_out.shape == triton_out.shape

    # Single-ULP differences come from the precomputed scalar h/w_scale
    # in the Triton kernel vs `torch.linspace` in the reference. Match
    # vLLM's tolerances for the same kernel.
    atol = {torch.float32: 5e-5, torch.bfloat16: 1e-2}[dtype]
    rtol = {torch.float32: 1e-5, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(triton_out, native_out, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", _VIT_POS_EMBED_DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_vit_pos_embed_temporal_repeat(dtype):
    """t > 1 must repeat the (h, w) spatial pattern verbatim."""
    device = "cuda"
    h, w = 16, 16
    t_single, t_multi = 1, 3

    torch.manual_seed(42)
    embed_weight = (
        torch.randn(
            _VIT_POS_EMBED_NUM_GRID_PER_SIDE * _VIT_POS_EMBED_NUM_GRID_PER_SIDE,
            _VIT_POS_EMBED_HIDDEN_DIM,
            device=device,
            dtype=dtype,
        )
        * 0.25
    )

    out_single = _triton_pos_embed_interpolate(
        embed_weight,
        t_single,
        h,
        w,
        _VIT_POS_EMBED_NUM_GRID_PER_SIDE,
        _VIT_POS_EMBED_SPATIAL_MERGE_SIZE,
        dtype,
    )
    out_multi = _triton_pos_embed_interpolate(
        embed_weight,
        t_multi,
        h,
        w,
        _VIT_POS_EMBED_NUM_GRID_PER_SIDE,
        _VIT_POS_EMBED_SPATIAL_MERGE_SIZE,
        dtype,
    )

    expected = out_single.repeat(t_multi, 1)
    torch.testing.assert_close(out_multi, expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Accuracy tests for `Qwen3VisionModel.rot_pos_emb`'s pos_ids construction.
# The new implementation lifts pos_ids generation to CPU (numpy + lru_cache)
# and ships a single H->D copy at the end. Previously pos_ids were built on
# device via a per-image torch.arange/expand/stack chain. The freq_table
# lookup is identical in both paths, so we only verify pos_ids equality —
# that guarantees the final `freq_table[pos_ids]` output matches bit-for-bit.
# ---------------------------------------------------------------------------


def _rot_pos_ids_gpu_reference(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Pre-vectorization GPU reference for pos_ids.

    Mirrors the original on-device implementation: per-image torch.arange
    + broadcast/expand/stack/repeat, written into a contiguous (total, 2)
    buffer on the same device as `grid_thw`.
    """
    device = grid_thw.device
    total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)

    offset = 0
    for num_frames, height, width in grid_thw:
        merged_h, merged_w = height // spatial_merge_size, width // spatial_merge_size

        block_rows = torch.arange(merged_h, device=device)
        block_cols = torch.arange(merged_w, device=device)
        intra_row = torch.arange(spatial_merge_size, device=device)
        intra_col = torch.arange(spatial_merge_size, device=device)

        row_idx = (
            block_rows[:, None, None, None] * spatial_merge_size + intra_row[None, None, :, None]
        )
        col_idx = (
            block_cols[None, :, None, None] * spatial_merge_size + intra_col[None, None, None, :]
        )

        row_idx = row_idx.expand(
            merged_h, merged_w, spatial_merge_size, spatial_merge_size
        ).reshape(-1)
        col_idx = col_idx.expand(
            merged_h, merged_w, spatial_merge_size, spatial_merge_size
        ).reshape(-1)

        coords = torch.stack((row_idx, col_idx), dim=-1)
        if num_frames > 1:
            coords = coords.repeat(num_frames, 1)

        num_tokens = coords.shape[0]
        pos_ids[offset : offset + num_tokens] = coords
        offset += num_tokens

    return pos_ids


_ROT_POS_IDS_GRIDS = [
    # Single image, varying (h, w)
    [(1, 4, 4)],
    [(1, 16, 16)],
    [(1, 32, 48)],
    [(1, 14, 20)],
    # Multi-frame video (t > 1)
    [(3, 16, 16)],
    [(5, 8, 12)],
    # Multi-image batch (mixed sizes)
    [(1, 16, 16), (1, 32, 32)],
    [(1, 8, 12), (1, 14, 20), (1, 32, 32)],
    # Mix of images and a video clip
    [(1, 16, 16), (3, 8, 12), (1, 14, 20)],
]


@pytest.mark.parametrize(
    "grid_thw_list",
    _ROT_POS_IDS_GRIDS,
    ids=["_".join(f"{t}x{h}x{w}" for t, h, w in cfg) for cfg in _ROT_POS_IDS_GRIDS],
)
def test_rot_pos_ids_matches_gpu_reference(grid_thw_list):
    """`rot_pos_ids` + cat (new path) must produce the same pos_ids tensor
    as the pre-vectorization on-device implementation."""
    spatial_merge_size = _VIT_POS_EMBED_SPATIAL_MERGE_SIZE
    device = "cuda"

    grid_thw = torch.tensor(grid_thw_list, dtype=torch.long, device=device)
    expected = _rot_pos_ids_gpu_reference(grid_thw, spatial_merge_size)

    # New path: per-(h, w) CPU build (lru_cache), per-image repeat, then
    # cat + single H->D transfer.
    pieces = [
        Qwen3VisionModel.rot_pos_ids(h, w, spatial_merge_size)
        if t == 1
        else Qwen3VisionModel.rot_pos_ids(h, w, spatial_merge_size).repeat(t, 1)
        for t, h, w in grid_thw_list
    ]
    actual = torch.cat(pieces, dim=0).to(device, non_blocking=True)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.cpu_only
def test_rot_pos_ids_lru_cache_hit():
    """Repeated (h, w, spatial_merge_size) keys must hit the lru_cache and
    return the same underlying tensor object (no recompute)."""
    Qwen3VisionModel.rot_pos_ids.cache_clear()
    a = Qwen3VisionModel.rot_pos_ids(16, 16, 2)
    b = Qwen3VisionModel.rot_pos_ids(16, 16, 2)
    assert a is b, "lru_cache should return the cached tensor object on hit"
    info = Qwen3VisionModel.rot_pos_ids.cache_info()
    assert info.hits >= 1 and info.misses >= 1


# ---------------------------------------------------------------------------
# L2 cache: per-(t, h, w) GPU rotary embeddings via _rotary_pos_emb_thw.
#
# Mirrors vLLM's get_rope_by_thw pattern: identical (t, h, w) returns the
# same on-device tensor object so subsequent rot_pos_emb calls only do a
# device-side torch.cat with no H->D transfer.
# ---------------------------------------------------------------------------


def _make_qwen3_vision_model_for_l2():
    """Build a minimally-initialized Qwen3VisionModel that exposes
    `_rotary_pos_emb_thw` and `rot_pos_emb` without loading any weights.

    Bypasses the heavy `__init__` (blocks, mergers, attn metadata buffers)
    by going through `__new__` so the class-level decorators (`@staticmethod`
    on `rot_pos_ids` and `@lru_cache` on `_rotary_pos_emb_thw`) stay intact.
    The mock wires only the attrs those cached methods touch:
    `spatial_merge_size`, `rotary_pos_emb` (a stub exposing the
    `rotary_cos_sin` cache that `_rotary_pos_emb_thw` indexes into),
    and `patch_embed.proj.weight` (read by `device`).
    """
    obj = Qwen3VisionModel.__new__(Qwen3VisionModel)
    torch.nn.Module.__init__(obj)
    obj.spatial_merge_size = 2

    # Mirror the real init: rope_dim = head_dim // 2 = 36, theta = 10000.
    rope_dim = 36
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    max_rope_seqlen = 8192
    seq = torch.arange(max_rope_seqlen, dtype=torch.float32)
    freqs = torch.outer(seq, inv_freq)
    # `_rotary_pos_emb_thw` slices `rotary_pos_emb.rotary_cos_sin` and
    # indexes with `pos_ids`. Stack cos/sin along dim 1 to match the
    # real `RotaryEmbedding` buffer layout `(max_pos, 2, freq_dim)`.
    rotary_cos_sin = torch.stack([freqs.cos(), freqs.sin()], dim=1).to("cuda")
    rotary_pos_emb = torch.nn.Module()
    rotary_pos_emb.rotary_cos_sin = rotary_cos_sin
    obj.rotary_pos_emb = rotary_pos_emb

    # patch_embed.proj.weight is what `Qwen3VisionModel.device` reads.
    obj.patch_embed = torch.nn.Module()
    obj.patch_embed.proj = torch.nn.Linear(1, 1, bias=False).to("cuda")
    return obj


def test_rotary_pos_emb_thw_returns_device_tensor():
    """Cached per-(t, h, w) rotary (cos, sin) pair must live on CUDA so
    subsequent rot_pos_emb calls do device-side cats (no H->D transfer)."""
    vm = _make_qwen3_vision_model_for_l2()
    vm._rotary_pos_emb_thw.cache_clear()

    cos, sin = vm._rotary_pos_emb_thw(1, 16, 16)
    assert cos.is_cuda and sin.is_cuda, "L2 cache must store cos/sin on device"
    assert cos.shape == sin.shape
    assert cos.shape[0] == 1 * 16 * 16
    # After gather + flatten the per-token dim is 2 * freq_dim (= 36).
    assert cos.shape[1] % 2 == 0


def test_rotary_pos_emb_thw_lru_cache_hit():
    """Same (t, h, w) must return the same cached (cos, sin) tuple
    (object identity, not equality)."""
    vm = _make_qwen3_vision_model_for_l2()
    vm._rotary_pos_emb_thw.cache_clear()
    a_cos, a_sin = vm._rotary_pos_emb_thw(1, 16, 16)
    b_cos, b_sin = vm._rotary_pos_emb_thw(1, 16, 16)
    assert a_cos is b_cos and a_sin is b_sin, (
        "L2 lru_cache must return the cached device tensors on hit"
    )
    info = vm._rotary_pos_emb_thw.cache_info()
    assert info.hits >= 1 and info.misses >= 1


def test_rot_pos_emb_l2_matches_per_tile():
    """rot_pos_emb on a multi-image grid must equal the per-tile (cos, sin)
    tensors concatenated along dim 0, bit-exact."""
    vm = _make_qwen3_vision_model_for_l2()
    vm._rotary_pos_emb_thw.cache_clear()

    grid_thw_list = [(1, 16, 16), (1, 32, 32), (1, 16, 16), (3, 8, 12)]
    cos_out, sin_out = vm.rot_pos_emb(grid_thw_list)

    cos_exp = torch.cat(
        [vm._rotary_pos_emb_thw(t, h, w)[0] for t, h, w in grid_thw_list],
        dim=0,
    )
    sin_exp = torch.cat(
        [vm._rotary_pos_emb_thw(t, h, w)[1] for t, h, w in grid_thw_list],
        dim=0,
    )
    torch.testing.assert_close(cos_out, cos_exp, atol=0, rtol=0)
    torch.testing.assert_close(sin_out, sin_exp, atol=0, rtol=0)


def test_rot_pos_emb_l2_no_device_transfer_on_hit():
    """After the first call warms the L2 cache for a (t, h, w), a second
    rot_pos_emb call on the same grid must not trigger any new miss."""
    vm = _make_qwen3_vision_model_for_l2()
    vm._rotary_pos_emb_thw.cache_clear()

    grid = [(1, 16, 16), (1, 32, 32), (1, 16, 16)]
    vm.rot_pos_emb(grid)  # warm
    miss_count = vm._rotary_pos_emb_thw.cache_info().misses

    vm.rot_pos_emb(grid)  # all hits
    info = vm._rotary_pos_emb_thw.cache_info()
    assert info.misses == miss_count, (
        f"second rot_pos_emb call should be all cache hits; got "
        f"{info.misses - miss_count} extra miss(es)"
    )
    # Per-tile cos/sin must be on CUDA so forward's torch.cat is device-side.
    for t, h, w in grid:
        cos, sin = vm._rotary_pos_emb_thw(t, h, w)
        assert cos.is_cuda and sin.is_cuda


def test_rot_pos_emb_cos_sin_matches_old_repeat_chain():
    """The new pre-computed-cos/sin path must produce the same per-token
    (cos, sin) after the forward's `.repeat(1, 2)` as the prior
    `freqs.repeat(1, 2).cos()/.sin()` chain."""
    vm = _make_qwen3_vision_model_for_l2()
    vm._rotary_pos_emb_thw.cache_clear()

    grid_thw_list = [(1, 16, 16), (1, 32, 32), (3, 8, 12)]

    # New path: gathered cos/sin then forward's `.repeat(1, 2)`.
    cos_new, sin_new = vm.rot_pos_emb(grid_thw_list)
    cos_new = cos_new.repeat(1, 2)
    sin_new = sin_new.repeat(1, 2)

    # Old path replica: build freqs via outer on the fly, then
    # `flatten(1).repeat(1, 2).cos()/.sin()`.
    rope_dim = 36
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    inv_freq = inv_freq.to("cuda")
    cos_pieces, sin_pieces = [], []
    for t, h, w in grid_thw_list:
        pos_ids = Qwen3VisionModel.rot_pos_ids(h, w, vm.spatial_merge_size)
        if t > 1:
            pos_ids = pos_ids.repeat(t, 1)
        pos_ids = pos_ids.to("cuda")
        max_hw = max(h, w)
        seq = torch.arange(max_hw, device="cuda", dtype=torch.float32)
        freq_table = torch.outer(seq, inv_freq)  # (max_hw, 18)
        freqs = freq_table[pos_ids].flatten(1)  # (total, 36)
        emb = freqs.repeat(1, 2)  # (total, 72)
        cos_pieces.append(emb.cos())
        sin_pieces.append(emb.sin())
    cos_old = torch.cat(cos_pieces, dim=0)
    sin_old = torch.cat(sin_pieces, dim=0)

    # The cos/sin formulas are identical; the only difference is that
    # the new path computes the outer product host-side at init, while
    # the old path computes it on-device per call. That's a single-ULP
    # fp32 gap (~1e-7).
    torch.testing.assert_close(cos_new, cos_old, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin_new, sin_old, atol=1e-6, rtol=1e-6)


@pytest.mark.cpu_only
def test_rotary_pos_emb_thw_instance_cache_does_not_pin_self_and_bounds_bytes():
    """The per-instance _rotary_pos_emb_thw cache must not prevent GC of Qwen3VisionModel
    and must evict LRU entries when the byte budget is exceeded."""
    import weakref

    vm = Qwen3VisionModel.__new__(Qwen3VisionModel)
    torch.nn.Module.__init__(vm)
    vm.spatial_merge_size = 2
    rope_dim = 36
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(64, dtype=torch.float32), inv_freq)
    rotary_pos_emb = torch.nn.Module()
    rotary_pos_emb.rotary_cos_sin = torch.stack([freqs.cos(), freqs.sin()], dim=1)
    vm.rotary_pos_emb = rotary_pos_emb
    vm.patch_embed = torch.nn.Module()
    vm.patch_embed.proj = torch.nn.Linear(1, 1, bias=False)

    # Bound to ~2 entries of (1, 8, 8) (each 64 * 36 * 4 * 2 = 18432 bytes).
    entry_bytes = 64 * 36 * 4 * 2
    vm._rotary_pos_emb_thw._max_bytes = entry_bytes * 2
    c1, s1 = vm._rotary_pos_emb_thw(1, 8, 8)
    c2, s2 = vm._rotary_pos_emb_thw(1, 6, 8)
    assert vm._rotary_pos_emb_thw(1, 8, 8)[0] is c1  # refresh (1, 8, 8) as MRU
    vm._rotary_pos_emb_thw(1, 8, 6)
    assert vm._rotary_pos_emb_thw._total_bytes <= entry_bytes * 2
    assert (1, 8, 8, None) in vm._rotary_pos_emb_thw._entries
    assert (1, 6, 8, None) not in vm._rotary_pos_emb_thw._entries
    # Oversize entries bypass caching without evicting valid entries.
    vm._rotary_pos_emb_thw(3, 8, 8)
    assert (3, 8, 8, None) not in vm._rotary_pos_emb_thw._entries
    assert (1, 8, 8, None) in vm._rotary_pos_emb_thw._entries
    # clear_blocks_cuda_graph flushes the rotary cache.
    vm._blocks_graph_runner = None
    vm.clear_blocks_cuda_graph()
    assert vm._rotary_pos_emb_thw._entries == {}
    assert vm._rotary_pos_emb_thw._total_bytes == 0

    # Re-populate before verifying immediate refcount drop (no reference cycle).
    c3, s3 = vm._rotary_pos_emb_thw(1, 8, 8)
    assert (1, 8, 8, None) in vm._rotary_pos_emb_thw._entries
    ref = weakref.ref(vm)
    del c1, s1, c2, s2, c3, s3, vm
    assert ref() is None, "_rotary_pos_emb_thw cache must not keep Qwen3VisionModel alive"


# ---------------------------------------------------------------------------
# Pre-computed cos/sin buffer (RotaryEmbedding.rotary_cos_sin) used by
# `_rotary_pos_emb_thw` to gather without firing per-forward
# `.cos()` / `.sin()` kernels.
# ---------------------------------------------------------------------------


def test_rope_cos_sin_buffers_match_hf_rotary():
    """The cos/sin cache exposed via `rotary_pos_emb.rotary_cos_sin` must
    bit-match HF's `Qwen3VLVisionRotaryEmbedding(dim=36)(max_hw).cos()`
    / `.sin()` output."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLVisionRotaryEmbedding as HFQwen3VLVisionRotaryEmbedding,
    )

    vm = _make_qwen3_vision_model_for_l2()
    hf = HFQwen3VLVisionRotaryEmbedding(36).to("cuda")
    atol = rtol = 1e-6
    # `rotary_cos_sin` is stacked along dim 1 as (max_pos, 2, freq_dim);
    # index 0 holds cos, index 1 holds sin.
    cos_cache = vm.rotary_pos_emb.rotary_cos_sin[:, 0, :]
    sin_cache = vm.rotary_pos_emb.rotary_cos_sin[:, 1, :]
    for max_hw in [16, 32, 48, 64, 100, 128]:
        ref_freqs = hf(max_hw)
        torch.testing.assert_close(cos_cache[:max_hw], ref_freqs.cos(), atol=atol, rtol=rtol)
        torch.testing.assert_close(sin_cache[:max_hw], ref_freqs.sin(), atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# argsort(window_index) equivalence with the prior scatter-assign inverse.
#
# Qwen2.5-VL's vision tower swaps
#   reverse_indices = torch.empty_like(window_index)
#   reverse_indices[window_index] = torch.arange(N, device=..., dtype=...)
# for
#   reverse_indices = torch.argsort(window_index)
# The two are mathematically the inverse permutation; argsort is one
# fused op vs the prior alloc + scatter pair.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# async_tensor_h2d helper (tensorrt_llm._utils).
# ---------------------------------------------------------------------------


def test_async_tensor_h2d_sequence_input():
    """List/tuple input -> device tensor with correct dtype and values."""
    from tensorrt_llm._utils import async_tensor_h2d

    out = async_tensor_h2d([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    assert out.is_cuda and out.dtype == torch.int32
    torch.testing.assert_close(out.cpu(), torch.tensor([1, 2, 3, 4], dtype=torch.int32))


def test_async_tensor_h2d_tensor_input():
    """CPU tensor input -> device tensor with cast applied and values
    preserved."""
    from tensorrt_llm._utils import async_tensor_h2d

    src = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float64)
    out = async_tensor_h2d(src, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    assert out.is_cuda and out.dtype == torch.float32
    torch.testing.assert_close(out.cpu(), src.to(torch.float32))


def test_maybe_pin_memory_idempotent_on_already_pinned():
    """A second call on an already-pinned tensor must return it unchanged
    (same Python object) -- the new `is_pinned()` guard skips the
    redundant `.pin_memory()` dispatch."""
    from tensorrt_llm._utils import maybe_pin_memory

    t = torch.tensor([1.0, 2.0, 3.0])
    pinned = maybe_pin_memory(t)
    if not pinned.is_pinned():
        pytest.skip("prefer_pinned() is False in this environment (confidential compute mode)")
    again = maybe_pin_memory(pinned)
    assert again is pinned


@pytest.mark.parametrize("n", [16, 256, 1024])
def test_argsort_matches_scatter_inverse(n):
    """argsort(perm) must equal the scatter-assign inverse permutation."""
    torch.manual_seed(n)
    window_index = torch.randperm(n, device="cuda", dtype=torch.long)

    # Old scatter-assign path.
    old = torch.empty_like(window_index)
    old[window_index] = torch.arange(n, device="cuda", dtype=window_index.dtype)
    # New argsort path.
    new = torch.argsort(window_index)

    torch.testing.assert_close(new, old, atol=0, rtol=0)
    # Functional check: applying `new` to `window_index` is identity.
    identity = window_index[new]
    torch.testing.assert_close(
        identity, torch.arange(n, device="cuda", dtype=window_index.dtype), atol=0, rtol=0
    )


# ---------------------------------------------------------------------------
# End-to-end Qwen3VLVisionBlock forward path.
#
# The pre-EXAONE-4.5 `apply_rotary_pos_emb_vision` (HF) accepted
# `cos / sin` of shape `(seq, head_dim)`; the post-EXAONE-4.5
# `RotaryEmbedding.apply_rotary_pos_emb` (TRT-LLM) expects
# `(seq, head_dim // 2)` and broadcasts. This test pushes one block
# through with the post-EXAONE shape so any future regression (e.g.
# re-introducing a stray `.repeat(1, 2)` on cos/sin) surfaces here
# rather than only at full-model CI.
# ---------------------------------------------------------------------------


def test_qwen3vl_vision_block_forward_end_to_end():
    """One `Qwen3VLVisionBlock.forward` call with random weights and the
    correct (post-EXAONE) `cos/sin` shape must not raise a broadcasting
    error in `apply_rope`."""
    from transformers import Qwen3VLConfig

    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLVisionBlock

    hf_config = Qwen3VLConfig(
        text_config={
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "intermediate_size": 256,
            "head_dim": 64,
            "rope_scaling": {
                "mrope_section": [8, 8, 8],
                "mrope_interleaved": True,
                "rope_type": "default",
            },
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "num_key_value_heads": 4,
            "vocab_size": 1024,
            "dtype": "bfloat16",
            "rope_theta": 10000.0,
            "tie_word_embeddings": False,
            "model_type": "qwen3_vl_text",
        },
        vision_config={
            "hidden_size": 1152,
            "num_heads": 16,  # head_dim = 72
            "depth": 1,
            "intermediate_size": 4304,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 2304,
            "out_hidden_size": 256,
            "deepstack_visual_indexes": [],
            "hidden_act": "gelu_pytorch_tanh",
            "model_type": "qwen3_vl",
            "initializer_range": 0.02,
        },
        architectures=["Qwen3VLForConditionalGeneration"],
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
    )

    mc = ModelConfig(pretrained_config=hf_config, attn_backend="TRTLLM")
    block = Qwen3VLVisionBlock(mc, layer_idx=0).to("cuda", dtype=torch.bfloat16)

    seq_len = 256
    head_dim = 72
    freq_dim = head_dim // 2  # 36 -- the (post-EXAONE) cos/sin last-dim

    hidden = torch.randn(seq_len, 1152, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(seq_len, freq_dim, device="cuda", dtype=torch.float32)
    sin = torch.randn(seq_len, freq_dim, device="cuda", dtype=torch.float32)
    position_ids = torch.arange(seq_len, dtype=torch.int32, device="cuda")

    metadata_cls = get_attention_backend("TRTLLM").Metadata
    attn_metadata = metadata_cls(
        max_num_requests=64,
        max_num_tokens=seq_len,
        kv_cache_manager=None,
    )
    attn_metadata.num_contexts = 1
    attn_metadata.request_ids = [1]
    attn_metadata.prompt_lens = [seq_len]
    attn_metadata.seq_lens = torch.tensor([seq_len], dtype=torch.int)
    attn_metadata.max_seq_len = seq_len
    attn_metadata.prepare()

    out = block(
        hidden,
        position_ids=position_ids,
        position_embeddings=(cos, sin),
        attn_metadata=attn_metadata,
    )
    assert out.shape == hidden.shape


def _metadata_fixture(dtype: torch.dtype, device: torch.device) -> SimpleNamespace:
    return SimpleNamespace(
        device=device,
        patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=SimpleNamespace(dtype=dtype))),
        metadata_cls=lambda **kwargs: SimpleNamespace(**kwargs),
        set_attn_max_seq_len=lambda _: None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_normalization_startup_follows_encoder_dtype(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, dtype: torch.dtype
) -> None:
    seen = []
    monkeypatch.setattr(
        modeling_qwen3vl,
        "normalize_vision_pixels",
        lambda pixels, normalization: seen.append((pixels, normalization)),
    )
    model = _metadata_fixture(dtype, torch.device("cpu"))
    model.model_config = SimpleNamespace(
        multimodal_config=MultimodalConfig(vision_gpu_normalize=enabled)
    )
    modeling_qwen3vl.Qwen3VisionModel.setup_attn_metadata(model, 16, {"attention": 4})
    assert len(seen) == int(enabled)
    if seen:
        pixels, spec = seen[0]
        assert pixels.dtype == torch.uint8
        assert pixels.is_contiguous()
        assert spec.out_dtype == dtype
        assert spec.compute_dtype is None
    assert model.attn_metadata.max_num_tokens == 16


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "enabled,dtype",
    [
        (None, torch.bfloat16),
        (False, torch.bfloat16),
        (True, torch.bfloat16),
        (True, torch.float16),
        (True, torch.float32),
    ],
)
@pytest.mark.parametrize(
    "input_kind",
    [
        "rgb",
        "array",
        "grayscale",
        "rgba",
        "float",
        "channel_first",
        "video",
        "mixed",
        "video_float",
        "image_with_fps",
        "image_with_videos_kwargs",
        "custom_mean",
        "custom_std",
        "resize",
        "nested",
        "no_rescale",
        "no_normalize",
        "no_elementwise",
        "output_float",
        "disable_rescale",
        "disable_normalize",
        "rescale_factor",
        "convert_rgb",
        "default_float64",
    ],
)
def test_normalization_processor_uses_config(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool | None,
    dtype: torch.dtype,
    input_kind: str,
) -> None:
    config = Qwen3VLConfig.from_dict(QWEN3_VL_8B_CONFIG)
    assert isinstance(config.text_config, Qwen3VLTextConfig)
    config.text_config.dtype = dtype
    hf_processor = MagicMock(
        return_value={
            "pixel_values": torch.zeros(1, 1536, dtype=torch.uint8),
            "pixel_values_videos": torch.zeros(1, 1536, dtype=torch.uint8),
        }
    )
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    hf_processor.image_processor = Qwen2VLImageProcessor(
        do_rescale=True,
        do_normalize=True,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        rescale_factor=1 / 255,
        patch_size=16,
        temporal_patch_size=2,
    )
    hf_processor.video_processor = copy.deepcopy(hf_processor.image_processor)
    if input_kind == "output_float":
        hf_processor.return_value["pixel_values"] = torch.zeros(1, 1536, dtype=torch.float32)
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_qwen2vl.AutoProcessor.from_pretrained",
        lambda *args, **kwargs: hf_processor,
    )
    options = {} if enabled is None else {"vision_gpu_normalize": enabled}
    processor = Qwen3VLInputProcessorBase("unused", config, MagicMock(), **options)
    image = Image.new("RGB", (32, 32))
    if input_kind == "array":
        image = np.zeros((32, 32, 3), dtype=np.uint8)
    elif input_kind in ("grayscale", "rgba"):
        image = Image.new("L" if input_kind == "grayscale" else "RGBA", (32, 32))
    elif input_kind == "float":
        image = np.zeros((32, 32, 3), dtype=np.float32)
    elif input_kind == "channel_first":
        image = np.zeros((3, 32, 32), dtype=np.uint8)
    mm_data = {"image": [image]}
    if input_kind in ("video", "mixed", "video_float"):
        frame = np.zeros((32, 32, 3), dtype=np.float32) if input_kind == "video_float" else image
        mm_data["video"] = [SimpleNamespace(frames=[frame, frame], metadata={})]
        if input_kind == "video":
            mm_data.pop("image")
    overrides = {
        "custom_mean": {"image_mean": [0.4, 0.5, 0.6]},
        "custom_std": {"image_std": [0.2, 0.3, 0.4]},
        "resize": {"do_resize": False},
        "nested": {"images_kwargs": {"do_normalize": False}},
        "image_with_fps": {"fps": 4.0},
        "image_with_videos_kwargs": {"videos_kwargs": {"fps": 4.0}},
        "disable_rescale": {"do_rescale": False},
        "disable_normalize": {"do_normalize": False},
        "rescale_factor": {"rescale_factor": 1 / 128},
        "convert_rgb": {"do_convert_rgb": False},
    }.get(input_kind, {})
    if input_kind == "no_rescale":
        hf_processor.image_processor.do_rescale = False
    elif input_kind == "no_normalize":
        hf_processor.image_processor.do_normalize = False
    elif input_kind == "no_elementwise":
        hf_processor.image_processor = SimpleNamespace(do_rescale=True, do_normalize=True)
    elif input_kind == "default_float64":
        monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.float64)
    processed = processor._preprocess("prompt", mm_data, overrides)
    expected = enabled is True and input_kind in (
        "rgb",
        "array",
        "video",
        "mixed",
        "image_with_fps",
        "image_with_videos_kwargs",
        "no_normalize",
        "default_float64",
    )
    assert bool(processed.get("vision_normalization")) is expected
    call_kwargs = hf_processor.call_args.kwargs
    rescale = call_kwargs.get("images_kwargs", {}).get("do_rescale", call_kwargs.get("do_rescale"))
    assert rescale is overrides.get("do_rescale", not expected and input_kind != "float")
    assert hf_processor.call_args.kwargs.get("do_normalize") is (
        False if expected else overrides.get("do_normalize")
    )
    if expected:
        assert set(processed["vision_normalization"]) == set(mm_data)
        for spec in processed["vision_normalization"].values():
            assert spec.out_dtype == dtype
            assert isinstance(spec, VisionNormalization)
            assert spec.image_mean == (None if input_kind == "no_normalize" else (0.5,) * 3)


@pytest.mark.cpu_only
def test_normalization_video_frame_options() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    frames = np.random.default_rng(42).integers(0, 256, (6, 64, 64, 3), dtype=np.uint8)
    media = {"video": [VideoData(frames, {"fps": 30.0})]}
    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    sampling = {"fps": 4.0}
    processor._vision_gpu_normalize = False
    reference = processor._preprocess(prompt, media, sampling)
    processor._vision_gpu_normalize = True
    options = {**sampling, "do_sample_frames": False}
    full = processor._preprocess(prompt, media, options)
    assert full["video_grid_thw"][0, 0].item() == 3
    assert full["pixel_values_videos"].dtype == torch.uint8
    assert "video" in full["vision_normalization"]

    sampled = processor._preprocess(prompt, media, sampling)
    assert 0 < sampled["video_grid_thw"][0, 0].item() < full["video_grid_thw"][0, 0].item()
    assert torch.equal(sampled["video_grid_thw"], reference["video_grid_thw"])
    assert torch.equal(sampled["input_ids"], reference["input_ids"])
    raw = sampled["pixel_values_videos"]
    assert raw.dtype == torch.uint8
    spec = sampled["vision_normalization"]["video"]
    actual = normalize_vision_pixels(raw.view(-1, 3, raw.shape[-1] // 3), spec).view(raw.shape)
    assert torch.equal(actual, reference["pixel_values_videos"].to(spec.out_dtype))

    for override in (
        {**options, "do_normalize": False},
        {"videos_kwargs": {"fps": 4.0, "do_rescale": False}},
        {"fps": 4.0, "videos_kwargs": {"image_mean": [0.2, 0.4, 0.6]}},
        {"do_resize": False, "videos_kwargs": {"fps": 4.0}},
    ):
        processor._vision_gpu_normalize = False
        expected = processor._preprocess(prompt, media, override)
        processor._vision_gpu_normalize = True
        result = processor._preprocess(prompt, media, override)
        assert "vision_normalization" not in result
        assert torch.equal(result["pixel_values_videos"], expected["pixel_values_videos"])


@pytest.mark.cpu_only
@pytest.mark.parametrize("wire_mode", ["strict", "auto", "off"])
def test_normalization_sampled_video_ipc(monkeypatch: pytest.MonkeyPatch, wire_mode: str) -> None:
    from tensorrt_llm import MultimodalEncoder
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.llmapi import MultimodalConfig

    processor = _make_qwen_media_processor("qwen3")
    media = {"video": [VideoData(np.zeros((6, 64, 64, 3), dtype=np.uint8), {"fps": 30.0})]}
    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    options = {"num_frames": 2}
    reference = processor._preprocess(prompt, media, options)

    def build_model(encoder: MultimodalEncoder) -> None:
        processor._vision_gpu_normalize = encoder.args.multimodal_config.vision_gpu_normalize
        encoder.input_processor = processor
        encoder._executor = MagicMock(_serve_engine_wire_mode=wire_mode)

    monkeypatch.setattr(MultimodalEncoder, "_build_model", build_model)
    with MultimodalEncoder(
        model="unused",
        gpus_per_node=1,
        multimodal_config=MultimodalConfig(vision_gpu_normalize=True),
    ) as encoder:
        result = processor._preprocess(prompt, media, options)
        assert encoder.args.multimodal_config.vision_gpu_normalize
    assert torch.equal(result["input_ids"], reference["input_ids"])
    assert torch.equal(result["video_grid_thw"], reference["video_grid_thw"])
    if wire_mode == "strict":
        assert "vision_normalization" not in result
        assert torch.equal(result["pixel_values_videos"], reference["pixel_values_videos"])
    else:
        assert "video" in result["vision_normalization"]
        assert result["pixel_values_videos"].dtype == torch.uint8


@pytest.mark.cpu_only
def test_normalization_video_float_output_retries_with_nested_host_options() -> None:
    from transformers import BatchFeature, Qwen3VLProcessor

    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    frames = np.full((4, 64, 64, 3), 42, dtype=np.uint8)
    media = {"video": [VideoData(frames, {"fps": 30.0})]}
    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    options = {"videos_kwargs": {"num_frames": 2}}
    processor._vision_gpu_normalize = False
    reference = processor._preprocess(prompt, media, options)
    processor._vision_gpu_normalize = True
    hf_processor = processor.processor
    assert isinstance(hf_processor, Qwen3VLProcessor)
    process: Callable[..., BatchFeature] = hf_processor.__call__

    def float_output(**kwargs: Any) -> BatchFeature:
        output = process(**kwargs)
        output["pixel_values_videos"] = output["pixel_values_videos"].float()
        return output

    with patch.object(type(hf_processor), "__call__", side_effect=float_output) as call:
        result = processor._preprocess(prompt, media, options)
    assert call.call_count == 2
    assert "videos_kwargs" in call.call_args.kwargs
    assert "vision_normalization" not in result
    assert torch.equal(result["pixel_values_videos"], reference["pixel_values_videos"])


@pytest.mark.parametrize(
    "device,options",
    [
        pytest.param(
            "cpu",
            {"do_sample_frames": True, "num_frames": 1, "video_metadata": {"fps": 30.0}},
            marks=pytest.mark.cpu_only,
            id="top-level-cpu",
        ),
        pytest.param(
            "cpu",
            {"fps": 4.0, "videos_kwargs": {"min_frames": 1, "max_frames": 1}},
            marks=pytest.mark.cpu_only,
            id="nested-cpu",
        ),
        pytest.param(
            "cuda",
            {"num_frames": 1},
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
            id="count-cuda",
        ),
    ],
)
def test_normalization_sampled_video_matches_cpu_processor(device: str, options: dict) -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    frames = np.empty((2, 64, 64, 3), dtype=np.uint8)
    frames[0], frames[1] = (32, 96, 192), (192, 32, 96)
    media = {"video": [VideoData(frames, {"fps": 30.0})]}
    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    original = copy.deepcopy(options)
    processor._vision_gpu_normalize = False
    reference = processor._preprocess(prompt, media, options)
    processor._vision_gpu_normalize = True
    result = processor._preprocess(prompt, media, options)
    assert options == original
    assert torch.equal(result["video_grid_thw"], reference["video_grid_thw"])
    assert torch.equal(result["input_ids"], reference["input_ids"])
    raw = result["pixel_values_videos"]
    assert raw.dtype == torch.uint8
    # Qwen selects the first frame and repeats it to complete the temporal patch.
    rgb = raw.view(-1, 3, raw.shape[-1] // 3)
    assert torch.equal(rgb, torch.from_numpy(frames[0, 0, 0]).view(1, 3, 1).expand_as(rgb))
    spec = result["vision_normalization"]["video"]
    actual = normalize_vision_pixels(rgb.to(device), spec).view(raw.shape)
    assert torch.equal(actual.cpu(), reference["pixel_values_videos"].to(spec.out_dtype))


@pytest.mark.cpu_only
def test_normalization_mixed_media_with_nested_sampling() -> None:
    from tensorrt_llm.inputs.multimodal_data import VideoData

    processor = _make_qwen_media_processor("qwen3")
    frames = np.random.default_rng(42).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8)
    media = {"image": [frames[0]], "video": [VideoData(frames, {"fps": 30.0})]}
    prompt = (
        "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|>"
    )
    options = {"videos_kwargs": {"num_frames": 2}}
    processor._vision_gpu_normalize = False
    reference = processor._preprocess(prompt, media, options)
    processor._vision_gpu_normalize = True
    result = processor._preprocess(prompt, media, options)
    assert torch.equal(result["input_ids"], reference["input_ids"])
    for modality, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
        grid = f"{modality}_grid_thw"
        assert torch.equal(result[grid], reference[grid])
        raw = result[key]
        assert raw.dtype == torch.uint8
        spec = result["vision_normalization"][modality]
        actual = normalize_vision_pixels(raw.view(-1, 3, raw.shape[-1] // 3), spec).view(raw.shape)
        assert torch.equal(actual, reference[key].to(spec.out_dtype))


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_normalization_metadata_survives_processor_output(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    config = Qwen3VLConfig.from_dict(QWEN3_VL_8B_CONFIG)
    assert isinstance(config.text_config, Qwen3VLTextConfig)
    config.text_config.dtype = dtype
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_qwen2vl.AutoProcessor.from_pretrained",
        lambda *args, **kwargs: MagicMock(),
    )
    processor = Qwen3VLInputProcessorBase("unused", config, MagicMock())
    spec = VisionNormalization(1 / 255, (0.5,) * 3, (0.5,) * 3, dtype)
    processed = {
        "input_ids": torch.zeros((1, 4), dtype=torch.long),
        "pixel_values": torch.zeros((4, 1536), dtype=torch.uint8),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "pixel_values_videos": torch.zeros((4, 1536), dtype=torch.uint8),
        "video_grid_thw": torch.tensor([[1, 2, 2]]),
        "vision_normalization": {"image": spec, "video": spec},
    }
    monkeypatch.setattr(processor, "_preprocess", lambda *args: processed)
    monkeypatch.setattr(processor, "get_mrope_config", lambda *args: {})
    monkeypatch.setattr(processor, "_postprocess", lambda input_ids: input_ids)
    _, extra = processor.call_with_text_prompt(
        {"prompt": "prompt", "multi_modal_data": {"image": [None], "video": [None]}}, MagicMock()
    )
    for modality, pixel_key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
        bucket = extra["multimodal_data"][modality]
        assert bucket[pixel_key].dtype == torch.uint8
        assert bucket["vision_normalization"] == spec


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("worker_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "do_rescale,do_normalize,scalar_statistics",
    [
        (True, True, False),
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, True, True),
    ],
)
def test_normalization_enabled_operations(
    dtype, default_dtype, worker_dtype, scalar_statistics, do_rescale, do_normalize
):
    import pickle

    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor(
        do_rescale=do_rescale,
        do_normalize=do_normalize,
        rescale_factor=1 / 127 if do_rescale else None,
        image_mean=(0.2 if scalar_statistics else [0.2, 0.4, 0.6]) if do_normalize else None,
        image_std=(0.1 if scalar_statistics else [0.1, 0.3, 0.7]) if do_normalize else None,
    )
    values = np.tile(np.arange(256, dtype=np.uint8).reshape(1, 256, 1), (2, 1, 3))
    pixels = torch.from_numpy(values).permute(2, 0, 1).contiguous()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        spec = vision_normalization_from_processor([values], processor, dtype)
        assert isinstance(spec, VisionNormalization)
        assert spec.rescale_factor == (processor.rescale_factor if do_rescale else None)
        assert spec.image_mean == (
            ((processor.image_mean,) * 3 if scalar_statistics else tuple(processor.image_mean))
            if do_normalize
            else None
        )
        assert spec.compute_dtype == default_dtype
        expected = processor.rescale_and_normalize(
            pixels,
            do_rescale=do_rescale,
            rescale_factor=processor.rescale_factor,
            do_normalize=do_normalize,
            image_mean=processor.image_mean,
            image_std=processor.image_std,
        ).to(dtype)
        spec = pickle.loads(pickle.dumps(spec))
        torch.set_default_dtype(worker_dtype)
        assert torch.equal(
            normalize_vision_pixels(pixels.reshape(3, -1), spec), expected.reshape(3, -1)
        )
    finally:
        torch.set_default_dtype(previous_dtype)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", ["empty", "noop", "no_elementwise", "custom_rescale", "custom_normalize"]
)
def test_normalization_builder_fallback(case):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    frames = [Image.new("RGB", (16, 16))]
    processor = Qwen2VLImageProcessor()
    if case == "empty":
        frames = []
    elif case == "noop":
        processor.do_rescale = processor.do_normalize = False
    elif case == "no_elementwise":
        processor = SimpleNamespace()
    else:
        setattr(processor, case.removeprefix("custom_"), lambda *args, **kwargs: None)
    assert vision_normalization_from_processor(frames, processor, torch.bfloat16) is None


def _normalization_processor_outputs(
    sample: str, modality: str, dtype: torch.dtype, custom_constants: bool
) -> tuple[torch.Tensor, torch.Tensor, VisionNormalization]:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    if sample == "all_values":
        values = torch.arange(1024, dtype=torch.int32).remainder(256).reshape(32, 32)
        pixels = torch.stack([values, values.roll(17), values.roll(71)]).to(torch.uint8)
        assert all(channel.unique().numel() == 256 for channel in pixels)
    else:
        default_path = Path(__file__).parents[3] / "integration/test_input_files/merlion.png"
        path = Path(os.environ.get("TRTLLM_TEST_IMAGE", default_path))
        if not path.is_file() or path.read_bytes().startswith(
            b"version https://git-lfs.github.com/spec/"
        ):
            pytest.skip("Real-image fixture is not materialized")
        with Image.open(path) as image:
            pixels = torch.from_numpy(np.asarray(image.convert("RGB").resize((53, 79))).copy())
        pixels = pixels.permute(2, 0, 1)
    mean = (0.4, 0.5, 0.6) if custom_constants else (0.5,) * 3
    std = (0.2, 0.3, 0.4) if custom_constants else (0.5,) * 3
    if modality == "image":
        processor = Qwen2VLImageProcessor(
            image_mean=list(mean),
            image_std=list(std),
            patch_size=16,
            temporal_patch_size=2,
            size={"shortest_edge": 4096, "longest_edge": 16384},
        )
        kwargs = {"images": [pixels]}
        pixel_key = "pixel_values"
    else:
        processor = Qwen3VLVideoProcessor(
            image_mean=list(mean),
            image_std=list(std),
            size={"shortest_edge": 4096, "longest_edge": 16384},
        )
        kwargs = {"videos": [torch.stack([pixels, pixels.flip(-1)])], "do_sample_frames": False}
        pixel_key = "pixel_values_videos"
    do_resize = sample == "real_image"
    expected = processor(**kwargs, do_resize=do_resize, return_tensors="pt")[pixel_key].to(dtype)
    raw = processor(
        **kwargs, do_resize=do_resize, do_rescale=False, do_normalize=False, return_tensors="pt"
    )[pixel_key]
    spec = vision_normalization_from_processor(
        [Image.fromarray(pixels.permute(1, 2, 0).numpy())], processor, dtype
    )
    assert spec is not None
    return raw, expected, spec


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("sample", ["all_values", "real_image"])
@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("custom_constants", [False, True])
def test_normalization_matches_cpu_processor(
    dtype: torch.dtype, sample: str, modality: str, custom_constants: bool
) -> None:
    raw, expected, spec = _normalization_processor_outputs(
        sample, modality, dtype, custom_constants
    )
    assert raw.dtype == torch.uint8
    assert torch.equal(
        normalize_vision_pixels(raw.view(-1, 3, raw.shape[-1] // 3), spec).view(raw.shape),
        expected,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("sample", ["all_values", "real_image"])
@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("custom_constants", [False, True])
@pytest.mark.parametrize("producer_dtype", [torch.float32, torch.float64])
def test_normalization_matches_gpu_processor(
    dtype: torch.dtype,
    sample: str,
    modality: str,
    custom_constants: bool,
    producer_dtype: torch.dtype,
) -> None:
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(producer_dtype)
        raw, expected, spec = _normalization_processor_outputs(
            sample, modality, dtype, custom_constants
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    with torch.device("cuda"):
        actual = normalize_vision_pixels(raw.cuda().view(-1, 3, raw.shape[-1] // 3), spec).view(
            raw.shape
        )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_normalization_mixed_raw_and_float_batches(dtype: torch.dtype) -> None:
    raw, expected, spec = _normalization_processor_outputs("all_values", "image", dtype, True)
    raw_video, expected_video, video_spec = _normalization_processor_outputs(
        "all_values", "video", dtype, False
    )
    grid = torch.tensor([[1, 2, 2]])
    params = [
        MultimodalParams(
            multimodal_data={
                "image": {
                    "pixel_values": raw,
                    "image_grid_thw": grid,
                    "vision_normalization": spec,
                },
                "video": {"pixel_values_videos": expected_video, "video_grid_thw": grid},
            }
        ),
        MultimodalParams(
            multimodal_data={
                "image": {"pixel_values": expected, "image_grid_thw": grid},
                "video": {
                    "pixel_values_videos": raw_video,
                    "video_grid_thw": grid,
                    "vision_normalization": video_spec,
                },
            }
        ),
    ]
    batched = modeling_qwen3vl._qwen3vl_build_batched_input(params)
    assert batched["pixel_values"].dtype == dtype
    assert torch.equal(
        batched["pixel_values"], torch.cat([expected, expected, expected_video, expected_video])
    )
    assert torch.equal(batched["grid_thw"], grid.repeat(4, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_normalization_does_not_compile_after_startup(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    model = _metadata_fixture(dtype, torch.device("cuda"))
    model.model_config = SimpleNamespace(
        multimodal_config=MultimodalConfig(vision_gpu_normalize=True)
    )
    modeling_qwen3vl.Qwen3VisionModel.setup_attn_metadata(model, 16, {"attention": 4})

    def unexpected_compile(*args, **kwargs) -> None:
        pytest.fail("Raw-pixel normalization compiled after encoder startup")

    monkeypatch.setattr(
        modeling_multimodal_utils._lookup_vision_pixels_kernel, "_do_compile", unexpected_compile
    )
    for count in (256, 1536, 4096 * 1536):
        pixels = torch.arange(count, device="cuda", dtype=torch.int32).to(torch.uint8)
        spec = VisionNormalization(1 / 255, (0.5,), (0.5,), dtype)
        expected = ((pixels.cpu().float() - 127.5) / 127.5).to(dtype)
        assert torch.equal(
            normalize_vision_pixels(pixels.view(1, 1, -1), spec).view(pixels.shape).cpu(),
            expected,
        )


def _normalization_transport_spec():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    return vision_normalization_from_processor(
        [Image.new("RGB", (16, 16))],
        Qwen2VLImageProcessor(image_mean=[0.25, 0.5, 0.75], image_std=[0.5] * 3),
        torch.bfloat16,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("modality", ["image", "video"])
def test_normalization_transport_item_selection(declared: bool, modality: str) -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemPartition,
    )

    spec = _normalization_transport_spec()
    pixel_key, grid_key = (
        ("pixel_values", "image_grid_thw")
        if modality == "image"
        else ("pixel_values_videos", "video_grid_thw")
    )
    count = len(spec)
    pixels = torch.arange(count * 3, dtype=torch.uint8).view(count, 3)
    # Matching the tuple's field count must not turn shared metadata into item data.
    param = MultimodalParams(
        multimodal_data={
            modality: {
                pixel_key: pixels,
                grid_key: torch.ones(count, 3, dtype=torch.int64),
                "vision_normalization": spec,
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [(modality, i) for i in range(count)],
                output_embedding_lengths=[1] * count,
                input_partitions={
                    modality: {
                        pixel_key: MultimodalItemPartition(),
                        grid_key: MultimodalItemPartition(),
                    }
                },
            ),
        }
    )
    copied_spec = copy.deepcopy(param).multimodal_data[modality]["vision_normalization"]
    assert type(copied_spec) is type(spec) and copied_spec == spec
    model = MultimodalModelMixin()
    if not declared:
        model.get_multimodal_item_partitions = lambda param, modality: None
    selected, lengths, selected_modality = model.prepare_multimodal_encoder_inputs(
        [(param, 3), (param, 1)]
    )[0]
    assert selected_modality == modality and lengths == (1, 1)
    assert selected.multimodal_data[modality]["vision_normalization"] is spec
    assert torch.equal(selected.multimodal_data[modality][pixel_key], pixels[[3, 1]])
    assert param.multimodal_data[modality]["vision_normalization"] is spec


@pytest.mark.cpu_only
@pytest.mark.parametrize("target_keywords", [None, ["image"], ["image.vision_normalization"]])
def test_normalization_transport_device(target_keywords) -> None:
    from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope

    spec = _normalization_transport_spec()
    pixels = torch.arange(12, dtype=torch.uint8)
    param = MultimodalParams(
        multimodal_data={"image": {"pixel_values": pixels, "vision_normalization": spec}}
    )
    # Exercise the CUDA dispatch without allocating a GPU or replacing metadata.
    with patch.object(torch.Tensor, "to", autospec=True, return_value=pixels) as move:
        param.to_device("multimodal_data", "cuda", target_keywords=target_keywords)
    assert move.call_count == (0 if target_keywords == ["image.vision_normalization"] else 1)
    assert param.multimodal_data["image"]["vision_normalization"] is spec
    param.to_device("multimodal_data", "cpu")
    assert param.multimodal_data["image"]["vision_normalization"] is spec
    with nccl_window_tensor_scope([param]) as scope:
        assert scope.escape(param) is param
    assert param.multimodal_data["image"]["vision_normalization"] is spec


def _normalization_transport_process(connection, payload) -> None:
    import pickle

    request = pickle.loads(payload)
    request.multimodal_params.to_tensor("multimodal_data")
    data = request.multimodal_params.multimodal_data["image"]
    normalized = normalize_vision_pixels(
        data["pixel_values"].reshape(3, -1), data["vision_normalization"]
    )
    connection.send(
        (data["vision_normalization"], data["pixel_values"].tolist(), normalized.tolist())
    )
    connection.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("producer_dtype", [torch.float32, torch.float64])
def test_normalization_transport_shared_handles_and_process(producer_dtype) -> None:
    import multiprocessing
    import pickle

    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.sampling_params import SamplingParams

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(producer_dtype)
        spec = _normalization_transport_spec()
        assert spec.compute_dtype == producer_dtype
    finally:
        torch.set_default_dtype(previous_dtype)
    pixels = torch.arange(12, dtype=torch.uint8)
    params = MultimodalParams(
        multimodal_data={"image": {"pixel_values": pixels, "vision_normalization": spec}}
    )
    params.to_handle("multimodal_data")
    assert params.multimodal_data["image"]["vision_normalization"] is spec
    assert isinstance(params.multimodal_data["image"]["pixel_values"], dict)
    request = GenerationRequest([1, 2], SamplingParams(), multimodal_params=params)
    # Use the IPC wire serializer without opening sockets.
    queue = ZeroMqQueue.__new__(ZeroMqQueue)
    queue.socket = queue.context = None
    queue.use_hmac_encryption = True
    queue.hmac_key = b"normalization-transport-test"
    wire = queue._prepare_data(request)
    restored = queue._parse_data(wire)
    restored_spec = restored.multimodal_params.multimodal_data["image"]["vision_normalization"]
    assert type(restored_spec) is type(spec) and restored_spec == spec
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_normalization_transport_process, args=(child, pickle.dumps(restored))
    )
    process.start()
    child.close()
    try:
        assert parent.poll(60), "Multimodal transport child did not respond"
        received_spec, received_pixels, received_normalized = parent.recv()
        process.join(60)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()
    assert type(received_spec) is type(spec) and received_spec == spec
    assert received_pixels == pixels.tolist()
    assert received_normalized == normalize_vision_pixels(pixels.reshape(3, -1), spec).tolist()
    unused = MultimodalParams(
        multimodal_data={"image": {"pixel_values": pixels, "vision_normalization": spec}}
    )
    unused.to_handle("multimodal_data")
    unused.release_handles()
    assert unused.multimodal_data["image"]["vision_normalization"] is spec


@pytest.mark.cpu_only
def test_normalization_transport_partial_encoder_cache() -> None:
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
    from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemPartition,
    )

    spec = _normalization_transport_spec()
    params = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.arange(6, dtype=torch.uint8).view(2, 3),
                "vision_normalization": spec,
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0), ("image", 1)],
                output_embedding_lengths=[1, 1],
                input_partitions={"image": {"pixel_values": MultimodalItemPartition()}},
            ),
        }
    )
    model = MultimodalModelMixin()
    cache = TensorLRUCache(64)
    cache.put("hit", torch.ones(1, 2))
    partition = model.partition_encoder_cache(params, cache, keys=["hit", "miss"])
    assert partition.miss_indices == [1]

    def encode(residuals):
        assert len(residuals) == 1
        image = residuals[0].multimodal_data["image"]
        assert image["vision_normalization"] is spec
        assert image["pixel_values"].tolist() == [[3, 4, 5]]
        return torch.full((1, 2), 2.0)

    model.encode_multimodal_inputs = encode
    model._encode_with_partial_cache([(params, partition)], cache)
    assert params.multimodal_data["image"]["vision_normalization"] is spec
    assert torch.equal(
        params.multimodal_data["multimodal_embedding"], torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    )
    assert torch.equal(cache.get("miss"), torch.full((1, 2), 2.0))
    encoder = MagicMock(side_effect=AssertionError("Request-local cached output must be reused"))
    attached = modeling_multimodal_utils.get_multimodal_embeddings(encoder, [params])
    encoder.assert_not_called()
    assert torch.equal(attached[0], params.multimodal_data["multimodal_embedding"])
    assert params.multimodal_data["image"]["vision_normalization"] is spec


@pytest.mark.cpu_only
@pytest.mark.parametrize(("tp_size", "pp_size", "rank"), [(4, 1, 3), (2, 2, 3)])
def test_qwen3vl_merger_mapping_is_unchanged(tp_size, pp_size, rank, monkeypatch):
    monkeypatch.setattr("tensorrt_llm.mapping.mpi_disabled", lambda: False)
    world_size = tp_size * pp_size
    mapping = Mapping(
        world_size=world_size, rank=rank, tp_size=tp_size, pp_size=pp_size, enable_attention_dp=True
    )
    config = ModelConfig(
        pretrained_config=SimpleNamespace(
            vision_config=SimpleNamespace(hidden_size=8, spatial_merge_size=2, out_hidden_size=8),
            text_config=SimpleNamespace(rms_norm_eps=1e-6, dtype=None),
        ),
        mapping=mapping,
        skip_create_weights_in_init=True,
    )

    actual = modeling_qwen3vl.Qwen3VLVisionPatchMerger(config).linear_fc2.mapping
    expected = Mapping(world_size=world_size, rank=rank, tp_size=1, pp_size=world_size)
    assert actual.to_dict() == expected.to_dict()
    assert actual.tp_group == expected.tp_group
    assert actual.pp_group == expected.pp_group


def _make_qwen_vision_encoder(rank, attention_dp, encoder_dp, pretrained_config, weights):
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        make_multimodal_encoder_model_config,
    )

    model = object.__new__(Qwen2_5_VLModel)
    torch.nn.Module.__init__(model)
    model.model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=attention_dp),
        multimodal_config=MultimodalConfig(encoder_data_parallel_size=encoder_dp),
        attn_backend="TRTLLM",
        max_num_tokens=256,
    )
    model.llm = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=torch.nn.Embedding(8, 64, dtype=torch.bfloat16, device="cuda")
        )
    )
    model.mm_encoder = modeling_qwen2vl.Qwen2VisionModelBase(
        make_multimodal_encoder_model_config(model.model_config),
        modeling_qwen2vl.Qwen2_5_VisionModel,
    ).cuda()
    model.mm_encoder.load_weights(weights)
    model.mm_encoder.visual.setup_attn_metadata(max_num_tokens=256)
    return model


def _make_qwen_vision_param(rank):
    grids = [[1, 4, 4], [1, 4, 8]] if rank == 0 else [[1, 8, 4]]
    lengths = [t * h * w // 4 for t, h, w in grids]
    return MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.randn(
                    sum(lengths) * 4, 24, generator=torch.Generator().manual_seed(100 + rank)
                ).cuda(),
                "image_grid_thw": torch.tensor(grids),
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                item_refs=[("image", i) for i in range(len(grids))],
                encoder_token_lengths=[length * 4 for length in lengths],
                output_embedding_lengths=lengths,
            ),
        }
    )


@torch.inference_mode()
def _run_qwen_vision_parallel_rank(config):
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VisionTransformerPretrainedModel,
    )

    attention_dp, encoder_dp = config
    rank = mpi_rank()
    torch.cuda.set_device(rank)
    torch.manual_seed(17)
    pretrained_config = Qwen2_5_VLConfig(
        vision_config=dict(
            depth=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=64,
            window_size=8,
            fullatt_block_indexes=[1],
            dtype="bfloat16",
        ),
        text_config=dict(max_position_embeddings=2048, rms_norm_eps=1e-6),
        dtype="bfloat16",
    )
    hf_tower = Qwen2_5_VisionTransformerPretrainedModel(pretrained_config.vision_config)
    weights = {"visual." + name: value for name, value in hf_tower.state_dict().items()}
    reference = _make_qwen_vision_encoder(rank, False, 2, pretrained_config, weights)
    model = _make_qwen_vision_encoder(rank, attention_dp, encoder_dp, pretrained_config, weights)
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.mm_encoder.parameters())

    # Different ADP owners have different image counts and token counts. TP
    # ranks instead receive the same requests. Then test an empty/cache-hit
    # owner and an iteration where every owner has no encoder work.
    param = _make_qwen_vision_param(rank if attention_dp else 0)
    lengths = param.item_metadata.output_embedding_lengths
    expected = reference.encode_multimodal_inputs([param])
    prepared = model.prepare_multimodal_encoder_inputs([(param, i) for i in range(len(lengths))])
    actual = torch.cat(model.forward_multimodal_encoder_items(prepared), dim=0)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
    if attention_dp:
        # Both owners' batches fit one encoder step, so they run as one encoder call.
        grouped = model._forward_multimodal_encoder_items(prepared, max_tokens=256, max_items=8)
        torch.testing.assert_close(torch.cat(grouped), expected, atol=2e-2, rtol=2e-2)
        outputs = model.forward_multimodal_encoder_items(prepared if rank == 0 else [])
        if rank == 0:
            torch.testing.assert_close(torch.cat(outputs), expected, atol=2e-2, rtol=2e-2)
        else:
            assert outputs == []
        assert model.forward_multimodal_encoder_items([]) == []
    # Exercise the production scheduler/cache publication boundary as well as
    # the direct model API. ADP peers with no producers still participate.
    from tensorrt_llm._torch.pyexecutor.engine.multimodal import MultimodalItemScheduler
    from tensorrt_llm._torch.pyexecutor.llm_request import (
        LlmRequest,
        initialize_multimodal_encoder_request,
        make_mm_encoder_transient_cache_key,
    )
    from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
    from tensorrt_llm.bindings import SamplingConfig

    model._multimodal_encoder_cache = TensorLRUCache(1 << 20)
    scheduler = MultimodalItemScheduler(
        model=model,
        encoder_max_num_tokens=256,
        encoder_batch_size=8,
        bytes_per_embedding=model.embedding_dim * model.embedding_dtype.itemsize,
        collective=model._encoder_parallel_layout.collective,
    )
    request = LlmRequest(
        request_id=rank + 1,
        max_new_tokens=1,
        input_tokens=[1, 2, 3],
        sampling_config=SamplingConfig(),
        is_streaming=False,
        py_multimodal_data=param.multimodal_data,
    )
    initialize_multimodal_encoder_request(request, max_num_tokens=256)
    state = request.py_mm_encoder_state
    for item_idx, length in enumerate(lengths):
        key = make_mm_encoder_transient_cache_key(request.request_id, item_idx)
        assert model._multimodal_encoder_cache.acquire(
            key, length * 128, retain_after_release=False
        )
        state.set_item_cache_key(item_idx, key, ready=False)
    scheduled = {request.request_id: list(range(len(lengths)))}
    if attention_dp and rank == 1:
        # A rank with no scheduled work participates without publishing output.
        scheduler.forward_items([], {})
    else:
        scheduler.forward_items([request], scheduled)
        cached = torch.cat(
            [model._multimodal_encoder_cache.get(key) for key in state.item_cache_keys]
        )
        torch.testing.assert_close(cached, expected, atol=2e-2, rtol=2e-2)
        assert all(state.item_ready)
    if attention_dp:
        scheduler.forward_items([], {})
    return parameter_bytes


@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.parametrize("attention_dp", [False, True], ids=["llm_tp", "llm_adp"])
@pytest.mark.parametrize("encoder_dp", [1, 2], ids=["encoder_tp", "encoder_dp"])
def test_qwen_vision_parallel_combinations(mpi_pool_executor, attention_dp, encoder_dp):
    import pickle
    import sys

    import cloudpickle
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
    results = list(
        mpi_pool_executor.map(_run_qwen_vision_parallel_rank, [(attention_dp, encoder_dp)] * 2)
    )
    assert results[0] == results[1] > 0


class _RecordingVisionEncoder(torch.nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.model_config = model_config
        self.weight = torch.nn.Parameter(torch.ones(1))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("decoder_backend", "override"),
    [("TRTLLM", None), ("TRTLLM", "VANILLA"), ("FLASHINFER", "VANILLA")],
)
def test_qwen_encoder_backend_preserves_decoder(decoder_backend: str, override: str | None) -> None:
    config = ModelConfig(
        pretrained_config=PretrainedConfig(
            text_config=PretrainedConfig(dtype=torch.float32),
            vision_config=PretrainedConfig(),
        ),
        attn_backend=decoder_backend,
        multimodal_config=MultimodalConfig(
            encoder_attention_backend={"vision": override} if override else None
        ),
    )
    config._frozen = True
    encoder = Qwen3VisionModelBase(config, _RecordingVisionEncoder)
    assert encoder.visual.model_config.attn_backend == (override or decoder_backend)
    assert encoder.model_config.extra_attrs is config.extra_attrs
    assert encoder.model_config._frozen
    if override is None:
        assert encoder.model_config is config
    assert config.attn_backend == decoder_backend


@pytest.mark.cpu_only
@pytest.mark.parametrize("override", [None, "VANILLA", "FLASHINFER"])
def test_qwen2_5_vl_encoder_override_drops_decoder_kv_cache_quant(
    override: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(modeling_qwen2vl, "Qwen2_5_VisionModel", _RecordingVisionEncoder)
    pretrained_config = PretrainedConfig(vision_config=PretrainedConfig(num_heads=1))
    pretrained_config.torch_dtype = torch.float32
    config = ModelConfig(
        pretrained_config=pretrained_config,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        multimodal_config=MultimodalConfig(
            encoder_attention_backend={"vision": override} if override else None
        ),
    )

    encoder = modeling_qwen2vl.Qwen2VisionModelBase(config, _RecordingVisionEncoder)

    vision = encoder.visual.model_config
    assert vision.attn_backend == (override or "TRTLLM")
    # The default keeps today's config. An override drops the decoder's FP8
    # KV-cache setting, which FlashInfer rejects without a KV cache.
    assert vision.quant_config.kv_cache_quant_algo == (None if override else QuantAlgo.FP8)
    assert config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8


@pytest.mark.cpu_only
def test_qwen_encoder_backend_declarations_preserve_fixed_hf_encoder() -> None:
    public_backends = frozenset({"TRTLLM", "FLASHINFER", "VANILLA"})
    for model_cls in (Qwen2_5_VLModel, Qwen3VLModel, Qwen3MoeVLModel):
        assert model_cls.supported_encoder_attention_backends == {"vision": public_backends}
    assert Qwen2VLModel.supported_encoder_attention_backends == {"vision": frozenset()}
    with pytest.raises(ValueError, match="vision.*cannot be changed"):
        _validate_encoder_attention_backend_support(
            Qwen2VLModel,
            MultimodalConfig(encoder_attention_backend={"vision": "VANILLA"}),
        )


def _qwen_per_modality_encoder(image, video):
    def encode(params):
        return [
            embeds
            for modality, embeds in (("image", image), ("video", video))
            if any(modality in p.multimodal_data for p in params)
        ]

    return encode


@pytest.mark.cpu_only
@pytest.mark.parametrize("distributes_items", [False, True])
@pytest.mark.parametrize("model_name", ["Qwen2VLModelBase", "Exaone4_5_ForConditionalGeneration"])
def test_qwen2vl_forward_encodes_mixed_items_in_prompt_order(
    model_name: str, distributes_items: bool, monkeypatch: pytest.MonkeyPatch
):
    # Qwen2-VL, Qwen2.5-VL and EXAONE 4.5 have their own forward. It reaches the encoder only
    # through the mixin entry. The distributed encoder gathers embeddings in prompt order.
    from tensorrt_llm._torch.models import modeling_exaone4_5
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        make_multimodal_encoder_model_config,
    )
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
    )

    module = modeling_exaone4_5 if model_name.startswith("Exaone") else modeling_qwen2vl
    image_rows, video_rows = torch.full((2, 4), 1.0), torch.full((3, 4), 2.0)
    param = MultimodalParams(
        multimodal_data={
            "image": {"pixel_values": torch.zeros(1)},
            "video": {"pixel_values_videos": torch.zeros(1)},
            # The prompt has the video first.
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("video", 0), ("image", 0)], output_embedding_lengths=[3, 2]
            ),
        }
    )
    model = object.__new__(getattr(module, model_name))

    model.mm_encoder = SimpleNamespace(forward=_qwen_per_modality_encoder(image_rows, video_rows))
    model.llm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None), forward=MagicMock(return_value=torch.zeros(1))
    )
    model.model_config = ModelConfig(
        pretrained_config=SimpleNamespace(disable_fuse_rope=True),
        mapping=Mapping(world_size=2, tp_size=2, rank=0),
        multimodal_config=MultimodalConfig(
            encoder_data_parallel_size=2 if distributes_items else None
        ),
    )
    make_multimodal_encoder_model_config(model.model_config)
    model._mm_token_ids = torch.tensor([1])
    # One replica that gets every item stands in for the real DP split.
    model._encode_multimodal_inputs_dp = MagicMock(
        side_effect=lambda params, encode: list(encode(params).split([3, 2]))
    )
    fused = []

    def fuse_input_embeds(_, input_ids, mm_embeds, **__):
        fused.append(mm_embeds)
        return input_ids, None

    monkeypatch.setattr(module, "fuse_input_embeds", fuse_input_embeds)

    def forward():
        model.forward(
            SimpleNamespace(num_contexts=1, num_generations=0),
            input_ids=torch.zeros(5, dtype=torch.int32),
            multimodal_params=[param],
        )

    if distributes_items:
        forward()
        torch.testing.assert_close(torch.cat(fused[0]), torch.cat([video_rows, image_rows]))
    else:
        # Inline vision returns two modality tensors, which cannot be sliced as one request.
        with pytest.raises(ValueError, match="Number of mm_embeds"):
            forward()
    assert model._encode_multimodal_inputs_dp.called == distributes_items


class _QwenWithProjectedPrimary(Qwen2_5_VLModel):
    def encode_multimodal_inputs(
        self, multimodal_params: list[MultimodalParams], **encoder_kwargs
    ) -> torch.Tensor:
        return super().encode_multimodal_inputs(list(multimodal_params), **encoder_kwargs) + 1


@pytest.mark.cpu_only
def test_qwen_inline_tower_returns_single_tensor():
    embeds = torch.tensor([[13.0], [17.0]])
    model = object.__new__(Qwen2_5_VLModel)
    torch.nn.Module.__init__(model)
    model.model_config = ModelConfig(pretrained_config=SimpleNamespace(disable_fuse_rope=True))
    model.mm_encoder = SimpleNamespace(forward=lambda params: embeds)
    model.llm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=torch.nn.Embedding(2, 1)),
        forward=lambda inputs_embeds, **kwargs: inputs_embeds,
    )
    model._mm_token_ids = torch.tensor([1])

    fused = model.forward(
        SimpleNamespace(num_contexts=1, num_generations=0),
        input_ids=torch.ones(2, dtype=torch.int32),
        multimodal_params=[MultimodalParams(multimodal_data={"image": {"pixel_values": embeds}})],
    )
    torch.testing.assert_close(fused, embeds)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("video_record", "model_cls"),
    [
        (None, Qwen2_5_VLModel),
        (MultimodalItemMetadata([("video", 0)]), Qwen2_5_VLModel),
        (MultimodalItemMetadata([], [], []), Qwen2_5_VLModel),
        (None, _QwenWithProjectedPrimary),
    ],
    ids=["no_record", "unknown_rows", "empty_record", "subclass_hook"],
)
def test_qwen2vl_inline_encoding_with_incomplete_item_layout(video_record, model_cls, monkeypatch):
    from tensorrt_llm.inputs.multimodal import MultimodalRuntimeData

    image_rows = torch.tensor([[11.0], [12.0]])
    video_rows = torch.tensor([[21.0], [22.0], [23.0]])
    image = {
        "image": {"pixel_values": image_rows, "image_grid_thw": torch.tensor([[1, 2, 4]])},
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
            [("image", 0)], output_embedding_lengths=[2]
        ),
    }
    video = {
        "video": {"pixel_values_videos": video_rows, "video_grid_thw": torch.tensor([[1, 2, 6]])}
    }
    if video_record is not None:
        video[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = video_record
    params = [
        MultimodalParams(
            multimodal_data=data,
            multimodal_runtime=MultimodalRuntimeData(0, 1, torch.arange(1, length + 1)),
        )
        for data, length in ((video, 3), (image, 2))
    ]
    model = object.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.model_config = ModelConfig(pretrained_config=SimpleNamespace(disable_fuse_rope=True))
    model.llm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=None), forward=MagicMock(return_value=torch.zeros(1))
    )
    model._mm_token_ids = torch.tensor([1])

    model.mm_encoder = object.__new__(modeling_qwen2vl.Qwen2VisionModelBase)
    torch.nn.Module.__init__(model.mm_encoder)
    with pytest.raises(ValueError, match="per-item output lengths"):
        model.validate_multimodal_request_data(video)

    # A custom tower without declared groups can still encode these raw inputs.
    model.mm_encoder = torch.nn.Module()
    model.mm_encoder.forward = MagicMock(
        side_effect=_qwen_per_modality_encoder(image_rows, video_rows)
    )
    model.validate_multimodal_request_data(video)
    model._encoder_forward_context = MagicMock()
    fusion = MagicMock(return_value=(None, None))
    monkeypatch.setattr(modeling_qwen2vl, "fuse_input_embeds", fusion)

    def active_rows(params):
        model.forward(
            SimpleNamespace(num_contexts=len(params), num_generations=0),
            input_ids=torch.zeros(len(params), dtype=torch.int32),
            multimodal_params=params,
        )
        return torch.cat(fusion.call_args.args[2])

    # The inline tower emits image then video. Keep these two outputs separate so that the
    # embedding helper does not store them against different request lengths.
    if model_cls is _QwenWithProjectedPrimary:
        torch.testing.assert_close(active_rows(params), torch.tensor([[12.0], [21.0]]))
        torch.testing.assert_close(active_rows(params[1:]), image_rows[:1] + 1)
        return
    torch.testing.assert_close(active_rows(params), torch.tensor([[11.0], [21.0]]))
    model.mm_encoder.forward.assert_called_once()
    model._encoder_forward_context.assert_not_called()
    assert all("multimodal_embedding" not in p.multimodal_data for p in params)
    params[0].multimodal_runtime = MultimodalRuntimeData(1, 2, torch.arange(1, 4))
    torch.testing.assert_close(active_rows(params[:1]), video_rows[1:2])
    model.mm_encoder.forward.reset_mock()
    torch.testing.assert_close(model._run_multimodal_encoder(params[:1]), video_rows)
    model.mm_encoder.forward.assert_not_called()


def pytest_generate_tests(metafunc):
    if "encoder_dp_model_cls" not in metafunc.fixturenames:
        return
    from tensorrt_llm._torch.models._arch_index import MODEL_ARCH_TO_MODULE
    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class

    models = {get_registered_model_class(arch) for arch in MODEL_ARCH_TO_MODULE}
    supported = sorted(
        (cls for cls in models if getattr(cls, "supports_mm_encoder_data_parallel", False)),
        key=lambda cls: cls.__name__,
    )
    assert supported
    metafunc.parametrize("encoder_dp_model_cls", supported, ids=lambda cls: cls.__name__)


@pytest.mark.cpu_only
def test_encoder_dp_model_forward_encodes_only_replica_items(encoder_dp_model_cls, monkeypatch):
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        make_multimodal_encoder_model_config,
    )
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
        MultimodalItemPartition,
    )
    from tensorrt_llm.mapping import Mapping

    # Exercise the registered model's forward up to the handoff to its decoder.
    # Replacing the tower with tagged embeddings makes the local item assignment observable.
    class EncoderFinished(Exception):
        pass

    values = torch.arange(4, dtype=torch.float32).reshape(4, 1)
    param = MultimodalParams(
        multimodal_data={
            "image": {"pixel_values": values},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", i) for i in range(4)],
                [1] * 4,
                [1] * 4,
                input_partitions={"image": {"pixel_values": MultimodalItemPartition()}},
            ),
        }
    )
    encoder = MagicMock(side_effect=AssertionError("Forward bypassed the encoder entry"))
    encoder.forward.side_effect = encoder.side_effect
    monkeypatch.setattr(encoder_dp_model_cls, "mm_encoder", encoder, raising=False)
    for rank in range(2):
        model = object.__new__(encoder_dp_model_cls)
        torch.nn.Module.__init__(model)
        model.model_config = ModelConfig(
            mapping=Mapping(world_size=2, tp_size=2, rank=rank),
            multimodal_config=MultimodalConfig(encoder_data_parallel_size=2),
        )
        make_multimodal_encoder_model_config(model.model_config)
        model.llm = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=torch.nn.Embedding(2, 1)),
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(hidden_size=1, torch_dtype=torch.float32)
            ),
        )
        model.deepstack_num_level = 0

        def encode(params):
            return torch.cat([p.multimodal_data["image"]["pixel_values"] for p in params])

        model.encode_multimodal_inputs = MagicMock(wraps=encode)
        model._exchange_encoder_status = lambda status: [status, status]
        expected_local = values[rank::2]

        def gather(local, row_counts):
            assert row_counts == [2, 2]
            torch.testing.assert_close(local, expected_local)
            return torch.cat((values[::2], values[1::2]))

        model._allgather_encoder_dp_output = gather
        run = model._run_multimodal_encoder

        def finish_encoder(*args, **kwargs):
            embeds = run(*args, **kwargs)
            torch.testing.assert_close(embeds, values)
            raise EncoderFinished

        monkeypatch.setattr(model, "_run_multimodal_encoder", finish_encoder)
        with pytest.raises(EncoderFinished):
            model.forward(
                SimpleNamespace(num_contexts=1, num_generations=0),
                input_ids=torch.zeros(4, dtype=torch.int32),
                multimodal_params=[param],
            )
        model.encode_multimodal_inputs.assert_called_once()
        (local_params,) = model.encode_multimodal_inputs.call_args.args
        torch.testing.assert_close(encode(local_params), expected_local)


def _replicated_encoder(tower, config):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig
    from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLVisionConfig

    from tensorrt_llm._torch.models.modeling_gemma4_audio import Gemma4AudioModel
    from tensorrt_llm._torch.models.modeling_gemma4mm import (
        Gemma4ForConditionalGeneration,
        Gemma4MultimodalEmbedder,
    )
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        make_multimodal_encoder_model_config,
    )

    encoder_config = make_multimodal_encoder_model_config(config)
    cls = Qwen2VLModel if tower == "qwen2_vision" else Gemma4ForConditionalGeneration
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    model.model_config = config
    model.llm = SimpleNamespace(model=SimpleNamespace(embed_tokens=torch.nn.Embedding(2, 16)))
    if tower == "qwen2_vision":
        vision_config = Qwen2VLVisionConfig(
            depth=1,
            embed_dim=16,
            hidden_size=16,
            num_heads=2,
            mlp_ratio=2,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=2,
        )
        vision_config._attn_implementation = "eager"
        model.mm_encoder = object.__new__(modeling_qwen2vl.Qwen2VisionModelBase)
        torch.nn.Module.__init__(model.mm_encoder)
        model.mm_encoder.model_config = encoder_config
        model.mm_encoder.visual = modeling_qwen2vl.Qwen2VisionTransformerPretrainedModel(
            vision_config
        )
    else:
        audio_config = Gemma4AudioConfig(
            hidden_size=16,
            output_proj_dims=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            subsampling_conv_channels=(8, 4),
            dtype=torch.float32,
        )
        model.model_dtype = torch.float32
        model.audio_tower = Gemma4AudioModel(
            encoder_config.copy_with(pretrained_config=audio_config)
        )
        model.embed_audio = Gemma4MultimodalEmbedder(
            16, 16, dtype=torch.float32, mapping=encoder_config.mapping
        )
    return model.eval()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "tower,attention_dp", [("qwen2_vision", False), ("gemma4_audio", False), ("gemma4_audio", True)]
)
@torch.inference_mode()
def test_replicated_encoder_rows_match_default(tower, attention_dp, monkeypatch):
    from tensorrt_llm._torch.models import multimodal_encoder_data_parallel as dp
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
        MultimodalItemPartition,
    )
    from tensorrt_llm.mapping import Mapping

    # The encoder produces one embedding per four vision patches or two per eight audio frames.
    rng = torch.Generator().manual_seed(73)
    if tower == "qwen2_vision":
        output_length = 1
        # Each replica receives both modalities. The tower returns one prompt-ordered tensor.
        grids = [{f"{m}_grid_thw": [1, 2, 2]} for m in ("video", "image", "image", "video")]
        data, *_ = _qwen_vl_item_grid_case(modeling_qwen2vl.Qwen2VisionModelBase, grids)
        for modality, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            data[modality][key] = torch.randn(8, 12, generator=rng)
    else:
        output_length = 2
        data = {
            "audio": {"audio_features": torch.randn(4, 8, 8, generator=rng)},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("audio", i) for i in range(4)],
                [4] * 4,
                [output_length] * 4,
                input_partitions={"audio": {"audio_features": MultimodalItemPartition.batched()}},
            ),
        }
    param = MultimodalParams(multimodal_data=data)
    tp = 2 if attention_dp else 4

    def config(rank, size):
        return ModelConfig(
            mapping=Mapping(world_size=tp, tp_size=tp, rank=rank, enable_attention_dp=attention_dp),
            multimodal_config=MultimodalConfig(encoder_data_parallel_size=size),
        )

    # Linear normally reserves a GPU workspace at construction. A replicated tower
    # must never call the collective, including on nonzero TP ranks.
    forbidden = MagicMock(side_effect=AssertionError("Replicated layer ran an all-reduce"))
    monkeypatch.setattr("tensorrt_llm._torch.distributed.AllReduce", lambda **_: forbidden)
    baseline = _replicated_encoder(tower, config(0, None))
    for weight in baseline.parameters():
        weight.uniform_(-0.2, 0.2, generator=rng)
    expected = baseline._run_multimodal_encoder([param])
    assert expected.shape == (4 * output_length, 16)
    status_groups = set()

    def communicator(mapping):
        def gather_status(values, *, prefer_cpu):
            assert prefer_cpu
            status_groups.add(tuple(mapping.tp_group))
            return [values] * mapping.tp_size

        return SimpleNamespace(
            tp_allgather=lambda obj: [obj] * mapping.tp_size, tp_allgather_int64=gather_status
        )

    monkeypatch.setattr(dp.Distributed, "get", communicator)
    for rank in range(tp):
        status_groups.clear()
        model = _replicated_encoder(tower, config(rank, 1 if attention_dp else 2))
        model.load_state_dict(baseline.state_dict())
        if attention_dp:
            # Both attention ranks supply a full batch. They share one encoder TP pass for each owner.
            prepared = model.prepare_multimodal_encoder_inputs([(param, i) for i in range(4)])
            with patch.object(
                model, "encode_multimodal_inputs", wraps=model.encode_multimodal_inputs
            ) as encode:
                actual = torch.cat(model._forward_multimodal_encoder_items(prepared))
            assert encode.call_count == 2
        else:
            by_replica = expected.reshape(4, output_length, 16)[[0, 2, 1, 3]].reshape(-1, 16)

            def gather(local, row_counts):
                assert row_counts == [2 * output_length] * 2
                torch.testing.assert_close(local, by_replica.chunk(2)[rank // 2])
                return by_replica

            model._allgather_encoder_dp_output = gather
            actual = model._run_multimodal_encoder([param])
        assert status_groups == {
            tuple(range(tp)),
            tuple(model._encoder_parallel_layout.mapping.tp_group),
        }
        torch.testing.assert_close(actual, expected)


@pytest.mark.cpu_only
def test_qwen3_video_cache_uses_each_clips_source_time_and_options() -> None:
    from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash

    processor = _make_qwen_media_processor("qwen3")
    process = create_input_processor_with_hash(processor)

    def request(clips: list[tuple[int, float]], do_rescale: bool = True) -> MultimodalParams:
        videos = [VideoData(np.full((4, 64, 64, 3), value, np.uint8), {}) for value, _ in clips]
        metadata = [
            {"total_num_frames": 8, "fps": fps, "frames_indices": [0, 2, 4, 6]} for _, fps in clips
        ]
        _, extra = process(
            {
                "prompt": "<|vision_start|><|video_pad|><|vision_end|>" * len(clips),
                "multi_modal_data": {"video": videos},
                "multi_modal_uuids": {"video": [str(value) for value, _ in clips]},
                "mm_processor_kwargs": {
                    "videos_kwargs": {"video_metadata": metadata, "do_rescale": do_rescale}
                },
            },
            SamplingParams(),
        )
        return MultimodalParams(
            multimodal_input=extra["multimodal_input"], multimodal_data=extra["multimodal_data"]
        )

    clip = (1, 4.0)
    first = request([clip])
    pair = request([(255, 8.0), clip])
    assert first.multimodal_input is not None and pair.multimodal_input is not None
    assert first.multimodal_input.multimodal_hashes == pair.multimodal_input.multimodal_hashes[1:]
    cache = TensorLRUCache(4096)
    initial = Qwen3VLModel.partition_encoder_cache(first, cache)
    assert initial is not None
    cache.put(initial.keys[0], torch.ones(1))
    hits = Qwen3VLModel.partition_encoder_cache(pair, cache)
    assert hits is not None and hits.miss_indices == [0]
    for changed in (request([(1, 8.0)]), request([clip], do_rescale=False)):
        assert changed.multimodal_input is not None
        assert (
            changed.multimodal_input.multimodal_hashes != first.multimodal_input.multimodal_hashes
        )
        misses = Qwen3VLModel.partition_encoder_cache(changed, cache)
        assert misses is not None and misses.miss_indices == [0]
