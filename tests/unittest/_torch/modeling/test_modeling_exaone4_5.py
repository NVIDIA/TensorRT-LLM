# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import os
import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List

import pytest
import torch
from _torch.modeling.test_modeling_multimodal import (
    MultimodalScenario,
    TestModelingMultimodal,
    check_multimodal_constructor_admission,
    tiny_qwen_vision_config,
    tiny_text_config,
)
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase
from utils.llm_data import llm_models_root

try:
    from transformers import (
        # pyrefly: ignore [missing-module-attribute]
        Exaone4_5_ForConditionalGeneration as HFExaone4_5ForConditionalGeneration,
    )
except ImportError:
    # Falls back to skipping HF-vs-TRT-LLM comparison on transformers < 5.8.
    HFExaone4_5ForConditionalGeneration = None

from tensorrt_llm._torch.model_config import _mirror_text_subconfig_attrs
from tensorrt_llm._torch.models.checkpoints.hf.exaone4_5_weight_mapper import (
    Exaone4_5HfWeightMapper,
)
from tensorrt_llm._torch.models.modeling_exaone4_5 import (
    Exaone4_5_ForConditionalGeneration,
    Exaone4_5Config,
    Exaone4_5InputProcessor,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi.llm import BaseLLM
from tensorrt_llm.sampling_params import SamplingParams

# Reduced-size config for fast unit testing. Layer counts are shrunk so the
# random-init HF model + TRT-LLM model fit on a single GPU while still
# exercising the LLLG sliding/full attention pattern and at least one vision
# full-attention block.
EXAONE_4_5_TEST_CONFIG = {
    "architectures": ["Exaone4_5_ForConditionalGeneration"],
    "image_token_id": 67,
    "model_type": "exaone4_5",
    "text_config": {
        "architectures": ["Exaone4ForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 53,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 27392,
        # Full LLLG cycle (4 layers) covers both sliding and full attention.
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "max_position_embeddings": 131072,
        "max_window_layers": 4,
        "model_type": "exaone4",
        "num_attention_heads": 40,
        "num_hidden_layers": 4,
        "num_key_value_heads": 8,
        "reorder_qk_norm": True,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "factor": 16.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
        "rope_theta": 1000000.0,
        "sliding_window": 4096,
        "sliding_window_pattern": "LLLG",
        "use_cache": True,
        "vocab_size": 153600,
    },
    "transformers_version": "5.8.0",
    "video_token_id": 68,
    "vision_config": {
        # Reduced depth; index 0 is a global-attention block so the global
        # path is exercised even at this size.
        "depth": 2,
        "dtype": "bfloat16",
        "fullatt_block_indexes": [0],
        "hidden_act": "silu",
        "hidden_size": 2048,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 5120,
        "model_type": "exaone4_5_vision",
        "num_heads": 32,
        "num_key_value_heads": 8,
        "out_hidden_size": 5120,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "tokens_per_second": 2,
        "window_size": 112,
    },
    "vision_end_token_id": 74,
    "vision_start_token_id": 73,
    "vision_token_id": 67,
    "vocab_size": 153600,
    # Source of tokenizer / image processor / video processor files at runtime.
    # Resolved against `LLM_MODELS_ROOT` (defaults to `/code/llm-models`).
    "_name_or_path": str(os.path.join(llm_models_root(), "EXAONE-4.5-33B")),
}

_EXAONE_4_5_ASSET_PATH = EXAONE_4_5_TEST_CONFIG.get("_name_or_path")


def _make_exaone4_model():
    """Build a two-layer EXAONE 4 decoder with random weights and its ModelConfig."""
    from transformers import Exaone4Config

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_exaone4 import Exaone4ForCausalLM

    config = Exaone4Config(
        architectures=["Exaone4ForCausalLM"],
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        sliding_window=4,
        sliding_window_pattern="LG",
        layer_types=["sliding_attention", "full_attention"],
        attention_dropout=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
        tie_word_embeddings=False,
    )
    model_config = ModelConfig(
        pretrained_config=config,
        attn_backend="TRTLLM",
        max_num_tokens=4,
        max_seq_len=32,
    )
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        with torch.device("cuda"):
            model = Exaone4ForCausalLM(model_config).eval()
        for parameter in model.parameters():
            if parameter.ndim == 1:
                parameter.fill_(1.0)
            else:
                parameter.normal_(mean=0.0, std=0.02)
    return model_config, model


def _make_exaone4_metadata():
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    metadata = TrtllmAttentionMetadata(
        max_num_requests=1,
        max_num_tokens=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        num_contexts=1,
        request_ids=[0],
    )
    metadata.max_seq_len = 32
    return metadata


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_exaone4_construction_and_forward() -> None:
    """Check EXAONE 4 construction, BF16 weights, and forward behavior."""
    from tensorrt_llm._torch.models.modeling_exaone4 import Exaone4ForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import MODEL_CLASS_MAPPING

    model_config, model = _make_exaone4_model()
    config = model_config.pretrained_config

    assert MODEL_CLASS_MAPPING["Exaone4ForCausalLM"] is Exaone4ForCausalLM
    assert isinstance(model, Exaone4ForCausalLM)
    assert model.config.torch_dtype == torch.bfloat16
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert len(model.model.layers) == 2
    assert [layer.self_attn.is_sliding for layer in model.model.layers] == [True, False]

    input_ids = torch.tensor([1, 5, 7, 9], dtype=torch.int32, device="cuda")
    position_ids = torch.arange(4, dtype=torch.int32, device="cuda")
    metadata = _make_exaone4_metadata()
    metadata.prepare()
    embeddings = model.model.embed_tokens(input_ids)
    logits = model(
        attn_metadata=metadata,
        input_ids=input_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    embedded_logits = model(
        attn_metadata=metadata,
        inputs_embeds=embeddings,
        position_ids=position_ids,
        return_context_logits=True,
    )
    changed_ids = torch.tensor([3, 6, 8, 9], dtype=torch.int32, device="cuda")
    changed_logits = model(
        attn_metadata=metadata,
        input_ids=changed_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )

    for output in (logits, embedded_logits, changed_logits):
        assert isinstance(output, torch.Tensor)
        assert output.shape == (4, config.vocab_size)
        assert torch.isfinite(output).all()
    torch.testing.assert_close(logits, embedded_logits, rtol=1e-2, atol=1e-2)
    assert not torch.allclose(logits[-1].float(), changed_logits[-1].float(), rtol=1e-2, atol=1e-2)
    bypass_logits = model.lm_head(model.model.norm(embeddings))
    assert not torch.allclose(logits[-1].float(), bypass_logits[-1].float(), rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
def test_exaone_media_tokenization_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import UserString
    from unittest.mock import patch

    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import BatchEncoding, PreTrainedTokenizerFast, ProcessorMixin

    # Older Transformers releases do not ship the EXAONE processor.
    class Processor(ProcessorMixin):
        def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
            self.tokenizer = tokenizer

    class CustomProcessor(Processor):
        pass

    class CustomTokenizer(PreTrainedTokenizerFast):
        pass

    monkeypatch.setattr(transformers, "Exaone4_5_Processor", Processor, raising=False)
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "16")
    markers = ["<|endofturn|>", "<vision>", "</vision>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(dict(zip(alphabet, range(len(alphabet)))), []))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(" ", "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    tokens = dict(
        tokenizer_object=backend,
        pad_token="[PAD]",
        additional_special_tokens=[*markers, "<|image_pad|>"],
    )
    tokenizer = PreTrainedTokenizerFast(**tokens)
    adapter = Exaone4_5InputProcessor.media_tokenizer
    assert adapter is not None
    for custom in (CustomProcessor(tokenizer), Processor(CustomTokenizer(**tokens))):
        original = custom.tokenizer
        adapter.install(custom)
        assert custom.tokenizer is original

    processor = Processor(tokenizer)
    config = SimpleNamespace(torch_dtype=torch.float32, vision_config=SimpleNamespace())
    with patch.object(AutoProcessor, "from_pretrained", return_value=processor):
        off = Exaone4_5InputProcessor("unused", config, tokenizer, enable_tokenization_cache=False)
        assert getattr(off.processor, "tokenizer") is tokenizer
        Exaone4_5InputProcessor("unused", config, tokenizer, enable_tokenization_cache=True)
    cached = getattr(processor, "tokenizer")
    options = dict(padding=True, padding_side="right", return_tensors="pt")
    image = "<vision><|image_pad|></vision>"
    for first in (image, "omitted"):
        prompt = [f"question {first}<|endofturn|>reply<|endofturn|>{image}"]
        actual = cached(prompt, **options)
        assert isinstance(actual, BatchEncoding)
        torch.testing.assert_close(dict(actual), dict(tokenizer(prompt, **options)))
    assert (cached._cache.requests, cached._cache.hits) == (2, 1)
    cached(["".join(markers) + "tail"], **options)
    assert set(markers) <= cached._cache._segments.keys()
    with patch.object(cached, "_tokenizer") as original:
        assert cached(["short"], **options) is original.return_value
        for override in (
            {"padding": False},
            {"padding_side": "left"},
            {"padding_side": UserString("right")},
            {"return_tensors": "np"},
            {"return_tensors": UserString("pt")},
            {"truncation": True},
        ):
            kwargs = {**options, **override}
            assert cached(prompt, **kwargs) is original.return_value
            original.assert_called_with(prompt, **kwargs)


@pytest.mark.cpu_only
def test_multimodal_constructor_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    from _torch.pyexecutor.multimodal_utils import validate_mm_request

    config = Exaone4_5Config(
        text_config=dict(**tiny_text_config(), architectures=["Exaone4ForCausalLM"]),
        vision_config=tiny_qwen_vision_config(monkeypatch),
    )
    model = check_multimodal_constructor_admission("Exaone4_5_ForConditionalGeneration", config)
    with pytest.raises(ValueError, match="does not accept precomputed multimodal embeddings"):
        validate_mm_request(model, {"multimodal_embedding": torch.ones(1, 2)})


def test_exaone4_5_config_normalizes_trailing_mtp_layer_types():
    config = copy.deepcopy(EXAONE_4_5_TEST_CONFIG)
    text_config = config["text_config"]
    text_config["_num_mtp_layers"] = 1
    text_config["num_nextn_predict_layers"] = 1
    layer_types = text_config["layer_types"]
    assert isinstance(layer_types, list)
    layer_types.append("sliding_attention")

    hf_config = Exaone4_5Config(**config)

    assert hf_config.text_config.layer_types == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert len(text_config["layer_types"]) == 5


def test_exaone4_5_config_preserves_unexpected_layer_type_mismatch():
    config = copy.deepcopy(EXAONE_4_5_TEST_CONFIG)
    text_config = config["text_config"]
    text_config["_num_mtp_layers"] = 1
    text_config["num_nextn_predict_layers"] = 1
    layer_types = text_config["layer_types"]
    assert isinstance(layer_types, list)
    layer_types.extend(["sliding_attention", "sliding_attention"])

    with pytest.raises(
        StrictDataclassClassValidationError, match=r"number of (?:layer types|`layer_types`)"
    ):
        Exaone4_5Config(**config)


@pytest.mark.cpu_only
def test_exaone4_5_config_preserves_strict_class_validation() -> None:
    with pytest.raises(StrictDataclassClassValidationError, match="output_attentions"):
        Exaone4_5Config(output_attentions=True, attn_implementation="sdpa")


@pytest.mark.cpu_only
def test_exaone4_5_language_model_shares_attention_registry(monkeypatch) -> None:
    """The language model registers its attention layers where the engine looks them up."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_exaone4_5

    built = []
    monkeypatch.setattr(modeling_exaone4_5.AutoModelForCausalLM, "from_config", built.append)
    config = Exaone4_5Config(**copy.deepcopy(EXAONE_4_5_TEST_CONFIG))
    # Without a local vision encoder; only the language model's config matters here.
    model_config = ModelConfig(
        pretrained_config=config, attn_backend="TRTLLM", disable_mm_encoder=True
    )

    Exaone4_5_ForConditionalGeneration(model_config)

    (llm_model_config,) = built
    assert llm_model_config.extra_attrs is model_config.extra_attrs


@pytest.mark.cpu_only
def test_exaone4_5_processor_rejects_media_it_cannot_read() -> None:
    """With a tokenizer in place of the HF processor, media is an error that names the cause."""
    processor = object.__new__(Exaone4_5InputProcessor)
    # Before transformers 5.8, AutoProcessor returns the tokenizer.
    processor._processor = object.__new__(PreTrainedTokenizerBase)
    request = {
        "prompt": "<vision><|image_pad|></vision>",
        "multi_modal_data": {"image": [torch.zeros(3, 28, 28)]},
    }

    with pytest.raises(ValueError, match="need its HF processor .transformers >= 5.8."):
        processor.call_with_text_prompt(request, None)


@pytest.mark.cpu_only
def test_exaone4_5_rejects_token_ids_with_multi_modal_data() -> None:
    """The public dispatch serves token IDs as sent; with multi_modal_data it rejects them before any decode."""
    if os.path.isfile(os.path.join(_EXAONE_4_5_ASSET_PATH, "tokenizer.json")):
        tokenizer = AutoTokenizer.from_pretrained(_EXAONE_4_5_ASSET_PATH)
    else:
        # Without the tokenizer files, a double that merges the same pair.
        vocab = {"a": [426], "b": [427], "ab": [890]}
        tokenizer = SimpleNamespace(encode=lambda text, **_: vocab[text], decode=lambda ids: "ab")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Two text pieces encoded apart. Their text encodes to other IDs.
    ids = encode("a") + encode("b")
    assert encode(tokenizer.decode(ids)) != ids

    decoded = []
    processor = object.__new__(Exaone4_5InputProcessor)
    # The hashing wrapper reads the config once a processor has served a request.
    processor._config = Exaone4_5Config(**copy.deepcopy(EXAONE_4_5_TEST_CONFIG))
    processor._tokenizer = SimpleNamespace(decode=lambda ids: decoded.append(ids) or "ab")
    processor._processor = lambda text, **_: {"input_ids": torch.tensor([encode(text[0])])}
    llm = object.__new__(BaseLLM)
    llm.shutdown = lambda: None
    llm.args = SimpleNamespace(disable_mm_encoder=False)
    llm.input_processor = processor
    llm._is_encoder_decoder_model = lambda: False

    for omitted in ({}, {"multi_modal_data": None}):
        assert llm._preprocess({"prompt_token_ids": ids, **omitted}, SamplingParams())[0] == ids
    empty = ({}, {"image": None}, {"image": []}, {"video": []}, {"image": [], "video": []})
    for media in (*empty, {"image": [torch.zeros(3, 28, 28)]}):
        with pytest.raises(ValueError, match="Cannot keep the prompt token IDs"):
            llm._preprocess({"prompt_token_ids": ids, "multi_modal_data": media}, SamplingParams())
    assert not decoded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_exaone4_5_language_model_replays_breakable_prefill_graph() -> None:
    """The real decoder body captures once, then replays new embeddings and token ids
    exactly as eager runs them."""
    from _torch.helpers import check_breakable_prefill_replay

    model_config, llm = _make_exaone4_model()
    model = object.__new__(Exaone4_5_ForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.llm = llm
    model.model_config = SimpleNamespace(disable_mm_encoder=False, extra_attrs={})
    metadata = _make_exaone4_metadata()

    def forward(inputs):
        metadata.prepare()
        return llm(attn_metadata=metadata, return_context_logits=True, **inputs)

    generator = torch.Generator(device="cuda").manual_seed(0)
    embeds = torch.randn((2, 4, 256), generator=generator, device="cuda").bfloat16()
    positions = torch.arange(4, dtype=torch.int32, device="cuda")
    steps = [
        {"inputs_embeds": embeds[0], "position_ids": positions},
        {"inputs_embeds": embeds[1], "position_ids": positions},
        # A text batch replays the same graph on the wrapper's token embeddings.
        {"input_ids": positions + 3, "position_ids": positions},
    ]
    attrs = {**model_config.extra_attrs, "attention_metadata": weakref.ref(metadata)}
    check_breakable_prefill_replay(model, attrs, forward, steps, num_tokens=4)


@dataclass(repr=False)
class TestExaone4_5Scenario(MultimodalScenario):
    """Scenario config for Exaone4.5 multimodal smoke tests."""

    pass


# Skip the whole class when local weights/processor assets are missing on
# disk so the test doesn't fail in environments that don't have them mirrored.
@pytest.mark.skipif(
    not _EXAONE_4_5_ASSET_PATH or not os.path.exists(_EXAONE_4_5_ASSET_PATH),
    reason=(
        "Exaone4.5 multimodal test requires weights / processor assets at "
        f"config _name_or_path (missing or not found): {_EXAONE_4_5_ASSET_PATH!r}"
    ),
)
class TestExaone4_5(TestModelingMultimodal):
    """Smoke tests for Exaone4.5 multimodal modeling.

    Requires transformers >= 5.8 (where Exaone4.5 was added). On older
    releases the HF reference model is unavailable and HF-vs-TRT-LLM
    comparison is skipped; the HF processor is unavailable too, so the
    scenarios run on a text prompt (see `get_scenarios`).
    """

    @property
    def skip_hf_inference(self) -> bool:
        return HFExaone4_5ForConditionalGeneration is None

    @property
    def trust_remote_code(self) -> bool:
        return True

    def get_model_config(self):
        return EXAONE_4_5_TEST_CONFIG

    def create_hf_config(self):
        # Production builds the model_config via `ModelConfig.from_pretrained`
        # which (1) derives `torch_dtype` from the (possibly nested) `dtype`
        # field and (2) mirrors text-side fields onto the parent VLM config.
        # The test constructs ModelConfig directly, so replicate both steps
        # here to keep top-level accessors (`torch_dtype`,
        # `max_position_embeddings`, ...) working.
        hf_config = super().create_hf_config()
        dtype = getattr(hf_config, "dtype", None)
        if dtype is None:
            text_config = getattr(hf_config, "text_config", None)
            if text_config is not None:
                dtype = getattr(text_config, "dtype", None)
        hf_config.torch_dtype = dtype
        _mirror_text_subconfig_attrs(hf_config)
        return hf_config

    def get_trtllm_model_class(self):
        return Exaone4_5_ForConditionalGeneration

    def get_hf_model_class(self):
        return HFExaone4_5ForConditionalGeneration

    def get_weight_mapper_class(self):
        return Exaone4_5HfWeightMapper

    def get_model_type(self):
        return "exaone4_5"

    def get_model_config_class(self):
        return Exaone4_5Config

    def get_hf_inputs(self, modality: str, prompt: List[str], media: List[str]):
        # On transformers < 5.8 there is no native EXAONE 4.5 processor, so
        # `AutoProcessor.from_pretrained` returns a `TokenizersBackend`
        # (itself a `PreTrainedTokenizerBase` subclass) without a
        # `.tokenizer` attribute. Monkey-patch `AutoProcessor.from_pretrained`
        # for the duration of the base implementation so it surfaces the
        # backend as its own tokenizer. On transformers >= 5.8 the native
        # processor already exposes `.tokenizer` and this is a no-op.

        original_from_pretrained = AutoProcessor.from_pretrained

        def patched_from_pretrained(*args, **kwargs):
            processor = original_from_pretrained(*args, **kwargs)
            if not hasattr(processor, "tokenizer"):
                object.__setattr__(processor, "tokenizer", processor)
            return processor

        AutoProcessor.from_pretrained = patched_from_pretrained
        try:
            return super().get_hf_inputs(modality, prompt, media)
        finally:
            AutoProcessor.from_pretrained = original_from_pretrained

    def get_scenarios(self) -> List[TestExaone4_5Scenario]:
        # On transformers < 5.8 `AutoProcessor.from_pretrained` returns the
        # tokenizer, which reads no media, so a request with media is
        # rejected. The scenarios then run on a text prompt: the forward
        # this test ran there before, when the media was dropped.
        processor = AutoProcessor.from_pretrained(_EXAONE_4_5_ASSET_PATH)
        if isinstance(processor, PreTrainedTokenizerBase):
            modalities = ["text"]
        else:
            modalities = ["image", "video", "multiple_image"]
        scenarios: List[TestExaone4_5Scenario] = [
            # ==== Modality sanity checks ====
            *(
                TestExaone4_5Scenario(
                    modality=modality,
                    use_cuda_graph=False,
                    chunked_prefill=False,
                    kv_cache_reuse=False,
                )
                for modality in modalities
            ),
            # ==== CUDA graph ====
            TestExaone4_5Scenario(
                modality=modalities[0],
                use_cuda_graph=True,
                chunked_prefill=False,
                kv_cache_reuse=False,
            ),
        ]
        # Paged context FMHA (triggered by chunked_prefill / kv_cache_reuse)
        # is forced on for correctness on Hopper (SM90); on Blackwell (SM100)
        # the trtllm-gen kernel set falls back to an unfused MHA path whose
        # output diverges from the non-paged context kernel even with a single
        # full-length chunk. Skip these scenarios outside SM90 until the
        # Blackwell paged-context fallback matches.
        if torch.cuda.is_available() and get_sm_version() == 90:
            scenarios.extend(
                [
                    TestExaone4_5Scenario(
                        modality=modalities[0],
                        use_cuda_graph=False,
                        chunked_prefill=True,
                        kv_cache_reuse=False,
                    ),
                    TestExaone4_5Scenario(
                        modality=modalities[0],
                        use_cuda_graph=False,
                        chunked_prefill=False,
                        kv_cache_reuse=True,
                    ),
                ]
            )
        return scenarios
