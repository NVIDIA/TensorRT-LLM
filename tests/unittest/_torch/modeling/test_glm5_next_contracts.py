# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM configuration, loading and vision ownership regressions without checkpoint files."""

from copy import deepcopy
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import pytest
import torch
from transformers import AutoConfig, BatchEncoding, PretrainedConfig

from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import Glm5NextMamba2Metadata
from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.glm5_next_weight_mapper import (
    audit_glm5_next_checkpoint,
)
from tensorrt_llm._torch.models.modeling_glm5_next import (
    SPARSE_MLP,
    Glm5NextAllReduce,
    Glm5NextDecoderLayer,
    Glm5NextForCausalLM,
    Glm5NextLinearAttention,
    Glm5NextMoE,
    Glm5NextMTP,
    Glm5NextRuntimeContext,
    Glm5NextSparseAttention,
    build_glm5_next_runtime_context,
    glm5_next_tp_reduces,
)
from tensorrt_llm._torch.models.modeling_glm5_next_vision import (
    Glm5NextInputProcessor,
    Glm5NextVisionModelBase,
    Glm5NextVLM,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.config_utils import get_glm5_next_layer_masks, is_glm5_next
from tensorrt_llm._torch.pyexecutor.engine.multimodal import setup_mm_encoder_cuda_graphs
from tensorrt_llm.llmapi.llm_args import MultimodalConfig, MultimodalEncoderCudaGraphConfig
from tensorrt_llm.mapping import Mapping


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 10,
    reason="requires Blackwell sparse MLA",
)
@torch.no_grad()
def test_registered_vlm_text_forward():
    from tensorrt_llm._torch.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig
    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class

    text_fields = _config().text_config.to_dict()
    text_fields.update(
        vocab_size=32,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        tie_word_embeddings=False,
        num_hidden_layers=1,
        layer_types=["deepseek_sparse_attention"],
        mlp_layer_types=["dense"],
        first_k_dense_replace=1,
        intermediate_size=512,
        max_position_embeddings=32,
    )
    config = Glm5NextConfig(
        text_config=Glm5NextTextConfig(**text_fields),
        vision_config=_config().vision_config,
        architectures=["Glm5NextForConditionalGeneration"],
        image_token_id=26,
        video_token_id=27,
        image_start_token_id=28,
        image_end_token_id=29,
        video_start_token_id=30,
        video_end_token_id=31,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
    )
    Glm5NextForConditionalGeneration = get_registered_model_class(
        "Glm5NextForConditionalGeneration"
    )
    assert Glm5NextForConditionalGeneration is Glm5NextVLM
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(17)
        model = Glm5NextForConditionalGeneration(
            ModelConfig(
                pretrained_config=config,
                attn_backend="TRTLLM",
                max_num_tokens=13,
                disable_mm_encoder=True,
            )
        )
        model.cuda().eval()
        for parameter in model.parameters():
            if parameter.ndim == 1:
                parameter.fill_(1)
            else:
                parameter.normal_(0, 0.05)

    assert isinstance(model.llm, Glm5NextForCausalLM)
    # The model fuses exactly the token ids that the input processor declares.
    processor = object.__new__(Glm5NextInputProcessor)
    processor._config = config
    assert model.multimodal_token_ids.tolist() == processor.get_mm_token_ids().tolist()
    assert len(model.llm.model.layers) == 1
    layer = model.llm.model.layers[0].self_attn
    assert isinstance(layer, Glm5NextSparseAttention)
    input_ids = torch.arange(1, 14, device="cuda", dtype=torch.long)
    position_ids = torch.arange(13, device="cuda", dtype=torch.long)
    embeddings = model.text_embedding_layer(input_ids)

    def make_metadata():
        # Supply storage only; the real sparse backend populates both pools.
        latent = torch.zeros(4, 8, 1, layer.kv_lora_rank, device="cuda", dtype=torch.bfloat16)
        index = torch.zeros(
            4, 8, 1, layer.indexer.cache_state_dim, device="cuda", dtype=torch.bfloat16
        )

        def get_latent_state_buffer(layer_idx):
            assert layer_idx == 0
            return latent

        def get_index_state_buffer(layer_idx):
            assert layer_idx == 0
            return index

        tables = torch.zeros(1, 256, device="cuda", dtype=torch.long)
        tables[0, :2] = torch.tensor([2, 0], device="cuda")
        prepared = object.__new__(Glm5NextMamba2Metadata)
        prepared.glm_block_tables = tables
        prepared.glm_ctx_cu_seqlens = [0, 13]
        prepared.glm_cached_lens_host = [0]
        return SimpleNamespace(
            kv_cache_manager=SimpleNamespace(
                tokens_per_block=8,
                get_latent_state_buffer=get_latent_state_buffer,
                get_index_state_buffer=get_index_state_buffer,
            ),
            seq_lens=torch.tensor([13], dtype=torch.int32),
            seq_lens_cuda=torch.tensor([13], device="cuda", dtype=torch.int32),
            num_contexts=1,
            num_ctx_tokens=13,
            num_generations=0,
            num_tokens=13,
            padded_num_tokens=None,
            all_rank_num_tokens=None,
            kv_lens_cuda=torch.tensor([13], device="cuda", dtype=torch.int32),
            mamba_metadata=prepared,
        )

    logits = model(
        attn_metadata=make_metadata(),
        input_ids=input_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    embedded_logits = model(
        attn_metadata=make_metadata(),
        input_ids=input_ids + 13,
        position_ids=position_ids,
        inputs_embeds=embeddings,
        return_context_logits=True,
    )
    changed_ids = input_ids.clone()
    changed_ids[:-1] += 13
    changed_logits = model(
        attn_metadata=make_metadata(),
        input_ids=changed_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )

    for output in (logits, embedded_logits, changed_logits):
        assert output.shape == (13, 32)
        assert output.dtype == torch.float32
        assert torch.isfinite(output).all()
    torch.testing.assert_close(embedded_logits, logits, rtol=0.02, atol=1e-3)
    assert not torch.allclose(changed_logits[-1], logits[-1], rtol=0.02, atol=1e-3)

    bypass_logits = model.llm.lm_head(model.llm.model.norm(embeddings)).float()
    assert not torch.allclose(logits, bypass_logits, rtol=0.02, atol=1e-3)


@pytest.mark.cpu_only
def test_config_fallback_round_trip(tmp_path):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from tensorrt_llm._torch.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

    fields = _config().to_dict()
    fields["architectures"] = ["Glm5NextForConditionalGeneration"]
    fields["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    config = Glm5NextConfig.from_dict(fields)
    config.save_pretrained(tmp_path)
    loaded = load_pretrained_config(str(tmp_path))
    assert isinstance(loaded, CONFIG_MAPPING["glm5_next"])
    assert isinstance(AutoConfig.from_pretrained(tmp_path), type(loaded))
    assert loaded.text_config.layer_types == fields["text_config"]["layer_types"]
    assert loaded.text_config.linear_attn_config == fields["text_config"]["linear_attn_config"]
    assert loaded.text_config.qk_head_dim == 256
    assert loaded.text_config.head_dim == 0
    assert loaded.vision_config.spatial_merge_size == 2
    assert loaded.quantization_config == fields["quantization_config"]
    assert get_glm5_next_layer_masks(loaded) == ([False, True], [True, False])
    # Registration must prefer native classes when the installed Transformers has them.
    if "transformers.models.glm5_next" in type(loaded).__module__:
        assert type(loaded) is not Glm5NextConfig
    else:
        assert type(loaded.text_config) is Glm5NextTextConfig


@pytest.mark.cpu_only
def test_config_fallback_matches_native():
    from tensorrt_llm._torch.configs.glm5_next import Glm5NextConfig

    native = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
    fields = _config().to_dict()
    fallback = Glm5NextConfig.from_dict(fields)
    reference = native.Glm5NextConfig.from_dict(fields)
    for key in (
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "hidden_size",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_head_dim",
        "head_dim",
        "v_head_dim",
        "index_topk",
        "index_kpool",
        "indexer_types",
        "linear_attn_config",
        "linear_head_dim",
        "linear_num_heads",
        "linear_conv_kernel_dim",
        "linear_lower_bound",
        "layer_types",
        "mlp_layer_types",
        "hc_mult",
        "hc_eps",
        "hc_sinkhorn_iters",
        "swiglu_limit",
    ):
        assert getattr(fallback.text_config, key) == getattr(reference.text_config, key), key
    for key in ("depth", "num_heads", "hidden_size", "spatial_merge_size", "patch_size"):
        assert getattr(fallback.vision_config, key) == getattr(reference.vision_config, key), key


@pytest.mark.cpu_only
def test_text_processing_without_native_processor(monkeypatch):
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.llmapi import SamplingParams

    monkeypatch.delitem(PROCESSOR_MAPPING_NAMES, "glm5_next", raising=False)
    # A tokenizer called on one string without return_tensors returns a flat list.
    tokenizer = Mock(return_value=SimpleNamespace(input_ids=[1, 2, 3]))
    with patch(
        "tensorrt_llm._torch.models.modeling_glm5_next_vision.AutoProcessor.from_pretrained"
    ) as load_processor:
        processor = Glm5NextInputProcessor("unused", _config(), tokenizer=tokenizer)
        tokens, extra = processor.call_with_text_prompt({"prompt": "hello"}, SamplingParams())
        assert tokens == [1, 2, 3]
        assert extra is None
        assert "return_tensors" not in tokenizer.call_args.kwargs
        load_processor.assert_not_called()
        with pytest.raises(RuntimeError, match="transformers==5.17.0"):
            processor.get_mm_max_tokens_per_item()


class _MergeTokenizer:
    """A fast tokenizer stand-in: characters with two-character merges, so a prompt's tail
    tokenizes differently from the same characters inside the whole prompt, as with BPE."""

    is_fast = True
    MERGES = frozenset({"ab", "cd", "th", "he", "in", "er"})

    def __init__(self, special_tokens: int = 0):
        self.special_tokens = special_tokens

    def num_special_tokens_to_add(self) -> int:
        return self.special_tokens

    def __call__(self, text, **kwargs):
        ids, offsets, i = [], [], 0
        while i < len(text):
            width = 2 if text[i : i + 2] in self.MERGES else 1
            ids.append(sum(ord(c) << (8 * k) for k, c in enumerate(text[i : i + width])))
            offsets.append((i, i + width))
            i += width
        return BatchEncoding({"input_ids": ids, "offset_mapping": offsets})


@pytest.mark.cpu_only
def test_text_processing_prefix_token_cache():
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.llmapi import SamplingParams

    tokenizer = _MergeTokenizer()
    cached = Glm5NextInputProcessor(
        "unused", _config(), tokenizer=tokenizer, enable_tokenization_cache=True
    )
    plain = Glm5NextInputProcessor("unused", _config(), tokenizer=tokenizer)
    chat = SamplingParams(add_special_tokens=False)  # the chat endpoint's default
    prompt = "the cache in their header " * 400
    for turn in range(4):
        prompt += f"turn {turn}: abcd other " * 50
        assert cached.call_with_text_prompt({"prompt": prompt}, chat) == (
            plain.call_with_text_prompt({"prompt": prompt}, chat)
        )
    cache = cached._prefix_token_cache
    assert (cache.hits, cache.misses) == (3, 1)
    # special tokens requested (the completions endpoint's default): the whole prompt is tokenized
    cached.call_with_text_prompt({"prompt": prompt + "abcd"}, SamplingParams())
    assert (cache.hits, cache.misses) == (3, 1)
    # a tokenizer that adds special tokens would give the cache other ids than the full tokenization
    adds_bos = Glm5NextInputProcessor(
        "unused", _config(), tokenizer=_MergeTokenizer(1), enable_tokenization_cache=True
    )
    assert adds_bos._prefix_token_cache is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,image_rescale,video_rescale",
    [
        ({}, True, False),
        ({"videos_kwargs": None}, True, False),
        ({"temporal_patch_size": 1}, True, False),
        ({"do_rescale": True, "do_sample_frames": True}, True, True),
        (
            {
                "images_kwargs": {"do_rescale": False},
                "videos_kwargs": {"do_rescale": True, "do_sample_frames": True},
            },
            False,
            True,
        ),
    ],
    ids=["defaults", "null-video-options", "patch-size", "flat-overrides", "modality-overrides"],
)
def test_mixed_processor_kwargs(overrides: dict, image_rescale: bool, video_rescale: bool) -> None:
    from PIL import Image

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.llmapi import SamplingParams

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    processor._processor = Mock(
        image_token="<|image|>",
        video_token="<|video|>",
        return_value={"input_ids": torch.tensor([[1, 2]])},
    )
    original = deepcopy(overrides)
    source = {"total_num_frames": 120, "fps": 30.0, "frames_indices": [0, 90]}
    processor.call_with_text_prompt(
        {
            "prompt": "<|image|><|video|>",
            "multi_modal_data": {
                "image": [Image.new("RGB", (28, 28))],
                "video": [VideoData(frames=[torch.zeros(3, 28, 28)] * 2, metadata=source)],
            },
            "mm_processor_kwargs": overrides,
        },
        SamplingParams(),
    )
    kwargs = processor._processor.call_args.kwargs
    assert kwargs["images_kwargs"].get("do_rescale", kwargs.get("do_rescale")) == image_rescale
    assert kwargs["videos_kwargs"].get("do_rescale", kwargs.get("do_rescale")) == video_rescale
    assert kwargs["videos_kwargs"]["do_sample_frames"] is False
    metadata = kwargs["videos_kwargs"]["video_metadata"][0]
    assert all(metadata[key] == value for key, value in source.items())
    # An option that is not a sampling option reaches the HF processor as given.
    assert kwargs.get("temporal_patch_size") == overrides.get("temporal_patch_size")
    assert overrides == original
    assert kwargs["images_kwargs"] is not overrides.get("images_kwargs")
    assert kwargs["videos_kwargs"] is not overrides.get("videos_kwargs")


@pytest.mark.cpu_only
def test_chat_video_url_binds_selector_with_null_video_options() -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.utils import MultimodalDataTracker
    from tensorrt_llm.serve.chat_utils import parse_chat_message_content_part

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    processor._processor = Mock(
        video_processor=SimpleNamespace(
            do_sample_frames=True, fps=2.0, max_duration=0, max_frames=2048
        )
    )
    tracker = MultimodalDataTracker(
        "glm5_next", processor=processor, mm_processor_kwargs={"videos_kwargs": None}
    )
    part = {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}
    parse_chat_message_content_part(part, tracker)["data"].close()
    selector = tracker.video_media_io_kwargs()["video"]["select_video_frames"]
    assert selector(20, 10.0, 10) == [0, 5, 10, 15]


@pytest.mark.cpu_only
def test_encoded_and_complete_clips_select_with_the_request_source_clock(monkeypatch) -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.utils import MultimodalDataTracker
    from tensorrt_llm.inputs.video import prepare_video_inputs
    from tensorrt_llm.serve import chat_utils

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    component = SimpleNamespace(do_sample_frames=True, fps=2.0, max_duration=0, max_frames=2048)
    processor._processor = Mock(video_processor=component)
    # Five 44-frame files report 22 FPS. The request corrects the clock of two clips to
    # 11 FPS. A record that only repeats the frame count keeps the file's clock.
    count_only = {"total_num_frames": 44}
    records = [{"fps": 11.0}, {**count_only, "duration": 4.0}, *[count_only] * 3]
    options = {"fps": 2, "video_metadata": records}
    tracker = MultimodalDataTracker("glm5_next", processor=processor, mm_processor_kwargs=options)
    make_media_io = Mock(wraps=chat_utils._make_media_io)
    monkeypatch.setattr(chat_utils, "_make_media_io", make_media_io)
    part = {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}}
    pixels = torch.arange(44, dtype=torch.uint8).reshape(44, 1, 1, 1)
    header = {"total_num_frames": 44, "fps": 22.0, "duration": 2.0}
    encoded = []
    for _ in records:
        chat_utils.parse_chat_message_content_part(part, tracker)["data"].close()
        # The loader plans the part within its budget of 10 frames and records the frames.
        select = make_media_io.call_args.args[2]["video"]["select_video_frames"]
        indices = select(44, 22.0, 10)
        encoded.append(VideoData(pixels[indices], {**header, "frames_indices": indices}))
    every_frame = {"frames_indices": [*range(44)]}
    complete = [VideoData(pixels, {**header, **every_frame})] * 3
    # A complete clip that carries its clock alone, or with its source indices, holds
    # every source frame as well.
    complete += [VideoData(pixels, {"fps": 22.0}), VideoData(pixels, {"fps": 22.0, **every_frame})]

    def timelines(clips):
        frames, prepared = prepare_video_inputs(
            clips, options, component, processor.video_frame_sampler
        )
        result = []
        for clip, record in zip(frames, prepared["video_metadata"]):
            indices = record["frames_indices"]
            # Each pixel holds its source index.
            assert clip.flatten().tolist() == indices
            result.append((indices, record["fps"] and [i / record["fps"] for i in indices]))
        return result

    corrected, native = [0, 6, 11, 17, 22, 28, 33, 39], [0, 11, 22, 33]
    expected = [(corrected, [i / 11 for i in corrected])] * 2
    expected += [(native, [i / 22 for i in native])] * 3
    assert timelines(encoded) == timelines(complete) == expected


@pytest.mark.cpu_only
def test_selector_follows_checkpoint_disabled_sampling() -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.media_io import _select_video_frame_indices
    from tensorrt_llm.inputs.registry import INPUT_PROCESSOR_REGISTRY

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    processor._processor = Mock(
        video_processor=SimpleNamespace(
            do_sample_frames=False, fps=2.0, max_duration=0, max_frames=2048
        )
    )

    def loaded_indices(mm_processor_kwargs: dict | None) -> list[int]:
        selector = INPUT_PROCESSOR_REGISTRY.video_frame_selector(processor, mm_processor_kwargs)
        # A 20-frame source at 10 FPS, loaded with an I/O cap of 10 frames.
        return _select_video_frame_indices(20, 10.0, 10, 0, selector)

    # Without a request override, the checkpoint's disabled sampling keeps the loader schedule.
    assert loaded_indices(None) == loaded_indices({"do_sample_frames": False})
    # An explicit FPS target still samples.
    assert loaded_indices({"fps": 2}) == [0, 5, 10, 15]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "options,expected_indices",
    [
        # The checkpoint samples at 1 FPS, as it does for an encoded file.
        ({}, [0, 10]),
        ({"fps": 2}, [0, 5, 10, 15]),
        # A count target turns sampling on, and the checkpoint rate places the frames.
        ({"num_frames": 4}, [0, 10]),
        ({"fps": 2, "do_sample_frames": False}, list(range(20))),
        ({"fps": 2, "do_sample_frames": None}, list(range(20))),
    ],
    ids=["checkpoint-rule", "fps-target", "count-target", "explicit-false", "explicit-null"],
)
def test_full_predecoded_video_sampling(options: dict, expected_indices: list[int]) -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.llmapi import SamplingParams

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    processor._processor = Mock(
        image_token="<|image|>",
        video_token="<|video|>",
        video_processor=SimpleNamespace(
            do_sample_frames=True, fps=1.0, max_duration=0, max_frames=2048
        ),
        return_value={"input_ids": torch.tensor([[1, 2]])},
    )
    frames = [torch.full((3, 1, 1), i, dtype=torch.uint8) for i in range(20)]
    clip = VideoData(frames, {"fps": 10.0, "duration": 2.0})
    processor.call_with_text_prompt(
        {
            "prompt": "<|video|>",
            "multi_modal_data": {"video": [clip]},
            "mm_processor_kwargs": {"videos_kwargs": options},
        },
        SamplingParams(),
    )
    kwargs = processor._processor.call_args.kwargs
    assert kwargs["videos_kwargs"]["do_sample_frames"] is False
    assert kwargs["videos_kwargs"]["video_metadata"][0]["frames_indices"] == expected_indices
    assert [frame[0, 0, 0].item() for frame in kwargs["videos"][0]] == expected_indices


@pytest.mark.cpu_only
def test_mixed_items_follow_the_prompt_markers():
    from PIL import Image

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.multimodal import get_multimodal_item_metadata
    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.llmapi import SamplingParams

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    processor._processor = Mock(
        image_token="<|image|>",
        video_token="<|video|>",
        video_processor=SimpleNamespace(do_sample_frames=False),
        return_value={"input_ids": torch.tensor([[1, 2]])},
    )
    video = VideoData(frames=[torch.zeros(3, 28, 28)] * 2, metadata={})
    _, extra = processor.call_with_text_prompt(
        {
            "prompt": "<|video|>then<|image|><|video|>",
            "multi_modal_data": {"image": [Image.new("RGB", (28, 28))], "video": [video, video]},
        },
        SamplingParams(),
    )
    metadata = get_multimodal_item_metadata(extra["multimodal_data"])
    assert metadata.item_refs == (("video", 0), ("image", 0), ("video", 1))


@pytest.fixture
def glm_processor():
    native = pytest.importorskip("transformers.models.glm5_next.processing_glm5_next")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    # pyrefly: ignore [missing-module-attribute]
    from transformers import Glm5NextImageProcessor, Glm5NextVideoProcessor, PreTrainedTokenizerFast

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor

    special_tokens = ["[UNK]", "<|image|>", "<|video|>", "<|begin_of_video|>", "<|end_of_video|>"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(dict(zip(special_tokens, range(5))), unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        additional_special_tokens=special_tokens[1:],
    )
    config = _config()
    config.image_token_id = tokenizer.convert_tokens_to_ids("<|image|>")
    config.text_config.vocab_size = len(tokenizer)
    processor = Glm5NextInputProcessor("unused", config, tokenizer=tokenizer)
    hf_processor = native.Glm5NextProcessor(
        image_processor=Glm5NextImageProcessor(do_resize=False),
        video_processor=Glm5NextVideoProcessor(do_resize=False),
        tokenizer=tokenizer,
    )
    processor._processor = hf_processor
    processor.config.image_token_id = hf_processor.image_token_id
    processor.config.video_token_id = hf_processor.video_token_id
    processor.config.text_config.vocab_size = len(tokenizer)
    return processor


@pytest.mark.cpu_only
def test_media_tokenization_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import UserString

    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast, ProcessorMixin
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor

    class _Glm5NextProcessor(ProcessorMixin):
        def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
            self.tokenizer = tokenizer

    monkeypatch.setattr(transformers, "Glm5NextProcessor", _Glm5NextProcessor, raising=False)
    monkeypatch.setitem(PROCESSOR_MAPPING_NAMES, "glm5_next", "Glm5NextProcessor")
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "16")
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(dict(zip(alphabet, range(len(alphabet)))), []))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(" ", "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    markers = [
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    ]

    class CustomTokenizer(PreTrainedTokenizerFast):
        pass

    tokens = dict(
        tokenizer_object=backend,
        pad_token="[MASK]",
        additional_special_tokens=[*markers, "<|image|>"],
    )
    tokenizer = PreTrainedTokenizerFast(**tokens)
    hf = _Glm5NextProcessor(tokenizer)
    adapter = Glm5NextInputProcessor.media_tokenizer
    assert adapter is not None
    custom = Mock(spec=type(hf), tokenizer=tokenizer)
    adapter.install(custom)
    assert custom.tokenizer is tokenizer
    hf.tokenizer = CustomTokenizer(**tokens)
    adapter.install(hf)
    assert type(hf.tokenizer) is CustomTokenizer
    hf.tokenizer = tokenizer
    slow = Mock(is_fast=False)
    slow.num_special_tokens_to_add.return_value = 0
    processor = Glm5NextInputProcessor(
        "unused", _config(), tokenizer=slow, enable_tokenization_cache=True
    )
    assert processor.get_prefix_token_cache() is None
    with patch("transformers.AutoProcessor.from_pretrained", return_value=hf):
        plain = Glm5NextInputProcessor("unused", _config(), tokenizer=_MergeTokenizer())
        assert plain.processor is hf and hf.tokenizer is tokenizer
        assert processor.processor is hf
    cached = hf.tokenizer
    assert isinstance(cached, adapter)
    options = dict(
        padding=False, padding_side="left", return_token_type_ids=False, return_tensors="pt"
    )
    image = "<|begin_of_image|><|image|><|end_of_image|>"
    for first in (image, "omitted"):
        prompt = [f"[MASK]<|user|>{first}<|assistant|>reply<|user|>{image}"]
        torch.testing.assert_close(
            dict(cached(prompt, **options)), dict(tokenizer(prompt, **options))
        )
    with patch.object(cached, "_tokenizer") as original:
        assert cached(["short"], **options) is original.return_value
        for override in (
            {"padding": True},
            {"return_token_type_ids": True},
            {"padding_side": "right"},
            {"padding_side": UserString("left")},
            {"return_tensors": "np"},
            {"return_tensors": UserString("pt")},
        ):
            kwargs = {**options, **override}
            assert cached(prompt, **kwargs) is original.return_value
            original.assert_called_with(prompt, **kwargs)
    assert (cached._cache.requests, cached._cache.hits) == (2, 1)
    result = cached(["".join(markers) + "tail"], **options)
    assert isinstance(result, BatchEncoding) and isinstance(result.input_ids, torch.Tensor)
    assert set(markers) <= cached._cache._segments.keys()
    truncated = dict(options, truncation=True, max_length=8)
    torch.testing.assert_close(
        dict(cached(prompt, **truncated)), dict(tokenizer(prompt, **truncated))
    )
    assert cached._cache.requests == 3

    adds_bos = PreTrainedTokenizerFast(**tokens)
    adds_bos.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="[MASK] $A", special_tokens=[("[MASK]", adds_bos.pad_token_id)]
    )
    assert adds_bos.num_special_tokens_to_add() == 1
    for inner in (tokenizer, adds_bos):
        hf = _Glm5NextProcessor(inner)
        with patch("transformers.AutoProcessor.from_pretrained", return_value=hf):
            proc = Glm5NextInputProcessor(
                "unused", _config(), tokenizer=adds_bos, enable_tokenization_cache=True
            )
            assert proc.get_prefix_token_cache() is None
            actual = getattr(proc.processor, "tokenizer")
        assert isinstance(actual, adapter) == (inner is tokenizer)
        assert torch.equal(actual(prompt, **options).input_ids, inner(prompt, **options).input_ids)


@pytest.mark.cpu_only
def test_video_selection_uses_source_clock() -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.video import VideoSamplingSpec, VideoSource

    sampler = Glm5NextInputProcessor.video_frame_sampler

    def select(component, options: dict, total: int, fps: float, cap: int) -> list[int]:
        # An encoded file's duration is its frame count over its FPS.
        source = VideoSource(total, fps, total / fps)
        return sampler.select(component, VideoSamplingSpec.from_kwargs(options), source, cap)

    # HF samples at 2 FPS and repeats the final source frame to complete an odd pair.
    component = SimpleNamespace(do_sample_frames=True, fps=2.0, max_duration=0, max_frames=2048)
    assert select(component, {}, 45, 10.0, 10) == [
        0,
        4,
        8,
        13,
        17,
        21,
        26,
        30,
        35,
        35,
    ]
    # The declared source count may far exceed the decode budget.
    assert select(component, {}, 3_000_000_001, 30.0, 4) == [
        0,
        1_000_000_000,
        2_000_000_000,
        3_000_000_000,
    ]
    # GLM samples by rate within the cap. A num_frames target only turns sampling on.
    assert select(component, {"num_frames": 2}, 120, 10.0, 2) == [0, 119]
    # A target above the source frame rate keeps the whole clip, as the native sampler does.
    assert select(component, {"fps": 6}, 14, 5.0, 14) == list(range(14))
    # max_frames caps the target before that comparison.
    assert select(component, {"fps": 40, "max_frames": 48}, 57, 30.0, 57) == list(range(40))
    # Without a duration, HF infers a whole-second span from the last timestamp. A complete
    # clip has one, its frame count over its FPS, as an encoded file does.
    no_duration = VideoSource(44, 10.0)
    indices = sampler.select(component, VideoSamplingSpec(), no_duration, 44)
    assert indices == [0, 4, 8, 13, 17, 22, 26, 31, 35, 40]


@pytest.mark.cpu_only
@pytest.mark.parametrize("tensor_images", [False, True], ids=["pil-image", "tensor-image"])
def test_mixed_processor_matches_separate_inputs(glm_processor, tensor_images):
    from PIL import Image

    from tensorrt_llm.inputs.multimodal_data import VideoData
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash
    from tensorrt_llm.llmapi import SamplingParams

    pil_image = Image.new("RGB", (28, 28), (64, 128, 192))
    tensor_image = (
        torch.tensor([64, 128, 192], dtype=torch.float32)[:, None, None].expand(3, 28, 28) / 255
    )
    media = {
        "image": [tensor_image if tensor_images else pil_image],
        "video": [
            VideoData(
                frames=[pil_image if tensor_images else tensor_image] * 2,
                metadata={"fps": 2, "frames_indices": [0, 1]},
            )
        ],
    }
    request = {
        "prompt": "<|video|><|image|>",
        "multi_modal_data": media,
        "mm_item_order": [{"modality": m, "index": 0} for m in ("video", "image")],
    }
    _, mixed = glm_processor(request, SamplingParams())
    for modality in ("image", "video"):
        _, separate = glm_processor.call_with_text_prompt(
            {"prompt": f"<|{modality}|>", "multi_modal_data": {modality: media[modality]}},
            SamplingParams(),
        )
        for key, expected in separate["multimodal_data"][modality].items():
            torch.testing.assert_close(
                mixed["multimodal_data"][modality][key], expected, rtol=0, atol=0
            )

    # With matching representations the wrapper can bind both occurrences for reuse.
    request["multi_modal_data"] = {**media, "image": [media["video"][0].frames[0]]}
    _, hashed = create_input_processor_with_hash(glm_processor)(request, SamplingParams())
    assert hashed["multimodal_input"].multimodal_run_lengths == [1, 1]


@pytest.mark.cpu_only
def test_processed_images_share_one_vision_call(glm_processor):
    from PIL import Image

    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.inputs.registry import create_input_processor_with_hash
    from tensorrt_llm.llmapi import SamplingParams

    process = create_input_processor_with_hash(glm_processor)
    params = []
    for width, color in ((112, "red"), (140, "blue")):
        image = Image.new("RGB", (width, 112), color)
        _, extra = process(
            {"prompt": "<|image|>", "multi_modal_data": {"image": [image]}}, SamplingParams()
        )
        assert extra is not None
        params.append(MultimodalParams(multimodal_data=extra["multimodal_data"]))

    assert [p.item_metadata.encoder_token_lengths for p in params] == [(64,), (80,)]
    model = Glm5NextVisionModelBase.__new__(Glm5NextVisionModelBase)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(extra_attrs={"encoder_max_num_tokens": 144})
    model.encode_batched = Mock(side_effect=lambda pixel_values, grid_thw: pixel_values[::4])
    expected = torch.cat([model([item])[0] for item in params])
    model.encode_batched.reset_mock()
    (actual,) = model(params)
    model.encode_batched.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_images", [1, 2])
def test_profiling_dummy_has_encoder_item_metadata(num_images: int) -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import (
        Glm5NextInputProcessor,
        _glm5_next_build_batched_input,
    )
    from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
        EncoderGroup,
        MultimodalModelMixin,
        encode_multimodal_by_groups,
    )
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    image_processor = Mock(
        return_value={
            "pixel_values": torch.zeros(num_images * 16, 12),
            "image_grid_thw": torch.tensor([[1, 4, 4]] * num_images),
        },
        max_image_tokens=4,
        merge_size=2,
    )
    processor._processor = SimpleNamespace(image_processor=image_processor)
    model = Mock(spec=MultimodalModelMixin, dtype=torch.float16)
    profiler = object.__new__(KvCacheCreator)
    profiler._llm_args = SimpleNamespace(disable_mm_encoder=False)
    profiler._profiling_stage_data = {"enable_mm_reqs": True}
    profiler._model_engine = SimpleNamespace(
        model=model,
        input_processor=processor,
        encoder_max_num_tokens=num_images * 16,
        encoder_batch_size=num_images,
    )

    profile = profiler._create_dummy_encoder_inputs()
    assert profile is not None
    params, _, _ = profile

    def encode(pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        assert grid_thw.shape == (num_images, 3)
        return pixel_values.new_zeros((pixel_values.shape[0] // 4, 2))

    output = encode_multimodal_by_groups(
        (EncoderGroup(("image", "video"), encode, _glm5_next_build_batched_input),), params
    )
    assert output.shape == (num_images * 4, 2)
    assert output.dtype == torch.float16
    metadata = params[0].item_metadata
    assert metadata is not None
    metadata.validate()
    assert metadata.item_refs == tuple(("image", i) for i in range(num_images))
    assert metadata.encoder_token_lengths == (16,) * num_images
    assert metadata.output_embedding_lengths == (4,) * num_images


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "requests,max_patches,expected_calls",
    [
        ([("video",), ("image",), ("image",)], 64, 2),
        ([("video",), ("video",)], 96, 1),
        ([("video", "image"), ("image",)], 80, 1),
    ],
    ids=["split-at-budget", "two-videos", "video-first-mixed"],
)
def test_mixed_vision_batch_matches_single_items(requests, max_patches, expected_calls):
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
        MultimodalParams,
    )

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())

    def encode_patches(pixel_values, grid_thw):
        assert len(pixel_values) <= max_patches
        widths = grid_thw[:, 2].repeat_interleave(grid_thw.prod(1) // 4)
        return pixel_values[::4] + widths[:, None]

    model = Glm5NextVisionModelBase.__new__(Glm5NextVisionModelBase)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(extra_attrs={"encoder_max_num_tokens": max_patches})
    model.encode_batched = Mock(side_effect=encode_patches)
    params = []
    expected = []
    for request_idx, modalities in enumerate(requests):
        data = {}
        costs = []
        for modality in modalities:
            grid, key, patches = (
                ([2, 4, 6], "pixel_values_videos", 48)
                if modality == "video"
                else ([1, 4, 4], "pixel_values", 16)
            )
            pixels = torch.arange(patches).reshape(-1, 1) + request_idx * 100
            data[modality] = {key: pixels, f"{modality}_grid_thw": torch.tensor([grid])}
            costs.append(patches)
            expected.append(pixels[::4] + grid[-1])
        data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
            [(m, 0) for m in modalities], output_embedding_lengths=[n // 4 for n in costs]
        )
        metadata = processor.get_mm_item_metadata([], data)
        assert metadata is not None
        metadata.validate()
        assert metadata.encoder_token_lengths == tuple(costs)
        data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata
        params.append(MultimodalParams(multimodal_data=data))

    singletons = torch.cat([model([item])[0] for item in params])
    model.encode_batched.reset_mock()
    (actual,) = model(params)
    assert model.encode_batched.call_count == expected_calls
    torch.testing.assert_close(actual, singletons, rtol=0, atol=0)
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)


@pytest.mark.cpu_only
def test_vision_item_costs_follow_local_indices() -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextInputProcessor
    from tensorrt_llm.inputs.multimodal import (
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
        MultimodalItemMetadata,
    )

    processor = Glm5NextInputProcessor("unused", _config(), tokenizer=Mock())
    record = MultimodalItemMetadata([("video", 0), ("image", 1), ("image", 0)])
    data = {
        "image": {"image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 4]])},
        "video": {"video_grid_thw": torch.tensor([[3, 2, 2]])},
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: record,
    }
    metadata = processor.get_mm_item_metadata([], data)
    assert metadata is not None
    assert metadata.encoder_token_lengths == (12, 8, 16)
    # The identity search reads these lengths to place each item.
    assert metadata.output_embedding_lengths == (3, 2, 4)

    data["video"] = {}
    assert processor.get_mm_item_metadata([], data) == record


def _materialize_meta(module: torch.nn.Module) -> None:
    """Allocate meta tensors on CUDA as ModelLoader does after MetaInitMode construction."""
    module._apply(lambda t: torch.empty_like(t, device="cuda") if t.is_meta else t)


def _config():
    config = PretrainedConfig(
        architectures=["Glm5NextForConditionalGeneration"],
        model_type="glm5_next",
        text_config=PretrainedConfig(
            architectures=["Glm5NextForCausalLM"],
            model_type="glm5_next_text",
            dtype="bfloat16",
            rms_norm_eps=1e-05,
            num_attention_heads=64,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=256,
            qk_rope_head_dim=0,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=2048,
            index_kpool=4,
            index_kpool_always_select_tail=True,
            hidden_size=256,
            num_hidden_layers=2,
            mlp_layer_types=["dense", "dense"],
            first_k_dense_replace=2,
            num_nextn_predict_layers=1,
            max_position_embeddings=1024,
            linear_attn_config={
                "num_heads": 64,
                "head_dim": 128,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
            },
        ),
        vision_config=PretrainedConfig(
            attention_bias=True,
            rms_norm_eps=1e-05,
            swiglu_limit=7.0,
            in_channels=3,
            depth=1,
            hidden_size=256,
            num_heads=4,
            intermediate_size=512,
            out_hidden_size=256,
            projection_intermediate_size=512,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
        ),
    )
    # The shared Transformers version predates this layer name. Attach the
    # synthetic schedule after its constructor validates the base config.
    config.text_config.layer_types = ["linear_attention", "deepseek_sparse_attention"]
    return config


@pytest.mark.cpu_only
@pytest.mark.parametrize("override", [None, "NCCL", "TWOSHOT"])
def test_allreduce_defaults_honor_user_strategy(override):
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import apply_model_defaults_to_llm_args

    args = TorchLlmArgs(
        model="/tmp/dummy_model", **({"allreduce_strategy": override} if override else {})
    )
    apply_model_defaults_to_llm_args(args, Glm5NextVLM.get_model_defaults(args))
    assert args.allreduce_strategy == (override or "ONESHOT")
    strategy = AllReduceStrategy[args.allreduce_strategy]
    with patch(
        "tensorrt_llm._torch.distributed.AllReduce", side_effect=lambda **kw: Mock()
    ) as create:
        reduction = Glm5NextAllReduce(Mapping(world_size=4, tp_size=4), strategy=strategy)
    assert create.call_args_list[0].kwargs["strategy"] == strategy
    reduction(torch.zeros(512, 8))
    reduction(torch.zeros(513, 8))
    if override:
        assert reduction.small is reduction.large
        assert reduction.small.call_count == 2
    else:
        assert create.call_args_list[1].kwargs["strategy"] == AllReduceStrategy.NCCL
        reduction.small.assert_called_once()
        reduction.large.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "architecture", ["Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]
)
@pytest.mark.parametrize("sm_100f, expected", [(True, "TRTLLM"), (False, "CUTLASS")])
def test_moe_auto_backend_prefers_trtllm_gen_on_blackwell(
    monkeypatch, architecture, sm_100f, expected
):
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    monkeypatch.setattr("tensorrt_llm._torch.model_config.is_sm_100f", lambda: sm_100f)
    nvfp4 = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    assert ModelConfig.resolve_moe_backend("AUTO", architecture) == expected
    assert ModelConfig.resolve_moe_backend("AUTO", architecture, quant_config=nvfp4) == expected
    assert ModelConfig.resolve_moe_backend("CUTLASS", architecture, quant_config=nvfp4) == "CUTLASS"


@pytest.mark.cpu_only
def test_mtp_rejects_unsupported_attention_dp_lm_head_sharding():
    from tensorrt_llm.llmapi import MTPDecodingConfig

    mapping = Mapping(
        world_size=4, tp_size=4, enable_attention_dp=True, enable_lm_head_tp_in_adp=True
    )
    with pytest.raises(NotImplementedError, match="tensor-parallel LM head"):
        Glm5NextForCausalLM(
            ModelConfig(
                pretrained_config=_config(),
                mapping=mapping,
                spec_config=MTPDecodingConfig(max_draft_len=3),
            )
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("model_config", "target_cls", "separate"),
    [
        (_config(), None, False),
        (_config().text_config, None, False),
        (
            SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"]),
            DecoderModelForCausalLM,
            False,
        ),
        (SimpleNamespace(num_nextn_predict_layers=1), Glm5NextForCausalLM, False),
        (SimpleNamespace(architectures=["Glm5NextForCausalLM"]), None, False),
        (SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"]), None, False),
        (SimpleNamespace(model_type="glm5_next_text", num_nextn_predict_layers=1), None, False),
        (SimpleNamespace(model_type="glm5_next", text_config=_config().text_config), None, False),
        (PretrainedConfig(model_type="deepseek_v3", num_nextn_predict_layers=1), None, True),
    ],
    ids=[
        "glm5_next",
        "glm5_next_text",
        "target_without_hook",
        "target_requires_shared_cache",
        "text_without_model_type",
        "composite_without_model_type",
        "text_without_architecture",
        "composite_without_architecture",
        "deepseek_v3",
    ],
)
def test_mtp_draft_layers_share_the_target_kv_cache(
    model_config: PretrainedConfig | SimpleNamespace, target_cls: type | None, separate: bool
) -> None:
    from tensorrt_llm._torch.speculative import update_spec_config_from_model_config
    from tensorrt_llm._torch.speculative.interface import should_use_separate_draft_kv_cache
    from tensorrt_llm.llmapi import MTPDecodingConfig

    spec_config = MTPDecodingConfig(max_draft_len=3)
    update_spec_config_from_model_config(spec_config, model_config, target_cls)
    assert should_use_separate_draft_kv_cache(spec_config) is separate


@pytest.mark.cpu_only
@pytest.mark.parametrize("model_type", ["glm5_next", "glm5_next_text"])
def test_model_type_recognition_does_not_hide_missing_schedule(model_type):
    config = SimpleNamespace(model_type=model_type, num_hidden_layers=1)
    assert is_glm5_next(config)
    with pytest.raises(ValueError, match="layer_types"):
        get_glm5_next_layer_masks(config)


@pytest.mark.cpu_only
def test_layer_masks_accept_composite_and_text_configs():
    config = _config()
    expected = ([False, True], [True, False])
    assert get_glm5_next_layer_masks(config) == expected
    assert get_glm5_next_layer_masks(config.text_config) == expected
    config.text_config.layer_types.pop()
    with pytest.raises(ValueError, match="num_hidden_layers"):
        get_glm5_next_layer_masks(config)
    config.text_config.layer_types = ["linear_attention", "unknown"]
    with pytest.raises(ValueError, match="must be exactly one"):
        get_glm5_next_layer_masks(config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_cuda_graph", [False, True])
def test_runtime_context_uses_prepared_schedules_and_live_lengths(is_cuda_graph):
    live_lengths = torch.tensor([6, 9], dtype=torch.int32)
    prepared = object.__new__(Glm5NextMamba2Metadata)
    prepared.glm_block_tables = torch.tensor([[0, 1], [2, 3]])
    prepared.glm_ctx_cu_seqlens = [0, 3]
    prepared.glm_cached_lens_host = [3, 5]
    metadata = SimpleNamespace(
        kv_cache_manager=object(),
        mamba_metadata=prepared,
        seq_lens=torch.tensor([3, 4]),
        num_contexts=1,
        num_ctx_tokens=3,
        num_tokens=7,
        kv_lens_cuda=live_lengths,
        is_cuda_graph=is_cuda_graph,
    )
    context = build_glm5_next_runtime_context(metadata)
    assert context.ctx_cu_seqlens is prepared.glm_ctx_cu_seqlens
    assert context.cached_lens is prepared.glm_cached_lens_host
    assert context.gen_tokens_per_request == 4
    torch.testing.assert_close(context.kv_lens, live_lengths)
    assert context.kv_lens.data_ptr() == live_lengths.data_ptr()
    # MTP rewinds the device lengths without changing the host prefill schedule.
    live_lengths[1] -= 2
    torch.testing.assert_close(
        build_glm5_next_runtime_context(metadata).kv_lens, torch.tensor([6, 7], dtype=torch.int32)
    )
    prepared.glm_block_tables = None
    with pytest.raises(RuntimeError, match="requires prepared glm_block_tables"):
        build_glm5_next_runtime_context(metadata)
    prepared.glm_block_tables = torch.tensor([[0, 1], [2, 3]])
    metadata.kv_lens_cuda = None
    with pytest.raises(ValueError, match="kv_lens_cuda"):
        build_glm5_next_runtime_context(metadata)
    metadata.kv_lens_cuda = live_lengths
    for invalid in (None, False, SimpleNamespace(glm_block_tables=prepared.glm_block_tables)):
        metadata.mamba_metadata = invalid
        with pytest.raises(AssertionError, match="Glm5NextMamba2Metadata"):
            build_glm5_next_runtime_context(metadata)


@pytest.mark.cpu_only
def test_checkpoint_routes_vision_and_optional_mtp_separately():
    config = _config()
    keys = [
        "model.visual.patch_embed.proj.weight",
        "model.language_model.layers.0.self_attn.A_log",
        "model.language_model.layers.2.eh_proj.weight",
        "lm_head.weight",
        "unexpected.weight",
    ]
    plain = audit_glm5_next_checkpoint(keys, config)
    mtp = audit_glm5_next_checkpoint(keys, config, num_mtp_layers=1)
    assert keys[0] in plain.ignored
    assert keys[2] in plain.ignored
    assert mtp.destinations["model.layers.2.eh_proj.weight"] == keys[2]
    assert mtp.destinations["model.layers.0.self_attn.A_log"] == keys[1]
    assert mtp.unresolved == ["unexpected.weight"]
    for invalid in (-1, 2):
        with pytest.raises(ValueError, match=f"cannot load {invalid} MTP layers"):
            audit_glm5_next_checkpoint(keys, config, num_mtp_layers=invalid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nvfp4_loader_preserves_calibrated_scales():
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    if get_sm_version() not in (100, 103):
        pytest.skip("NVFP4 comparison requires SM100/103")
    config = ModelConfig(quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16))

    def build():
        return GatedMLP(
            hidden_size=128,
            intermediate_size=256,
            bias=False,
            dtype=torch.bfloat16,
            config=config,
            swiglu_limit=7.0,
        )

    with torch.device("cuda"):
        reference = build()
        # The model loader path: meta construction, then uninitialized allocation.
        with MetaInitMode():
            actual = build()
    _materialize_meta(actual)
    generator = torch.Generator().manual_seed(19136)
    groups = {}
    for name, rows, cols in (
        ("gate_proj", 256, 128),
        ("up_proj", 256, 128),
        ("down_proj", 128, 256),
    ):
        groups[name] = {
            "weight": torch.randint(
                0, 256, (rows, cols // 2), dtype=torch.uint8, generator=generator
            ),
            "weight_scale": torch.ones(rows, cols // 16, dtype=torch.float8_e4m3fn),
            "input_scale": torch.tensor(0.01),
            "weight_scale_2": torch.tensor(0.02),
        }
    reference.gate_up_proj.load_weights([groups["gate_proj"], groups["up_proj"]])
    reference.down_proj.load_weights([groups["down_proj"]])
    weights = {
        f"{name}.{label}": tensor
        for name, group in groups.items()
        for label, tensor in group.items()
    }
    Glm5NextForCausalLM._fill_module(
        None, actual, "dense", "", [(key, key) for key in weights], weights, torch.device("cuda")
    )
    for name in ("gate_up_proj", "down_proj"):
        loaded, expected = getattr(actual, name), getattr(reference, name)
        for scale in ("input_scale", "weight_scale_2", "alpha"):
            torch.testing.assert_close(getattr(loaded, scale), getattr(expected, scale))
            assert torch.all(getattr(loaded, scale) > 0)
        # No KV scales in the checkpoint: they keep their construction value.
        for scale in ("kv_scales", "inv_kv_scales"):
            torch.testing.assert_close(
                getattr(loaded, scale), torch.ones_like(getattr(loaded, scale))
            )
    x = torch.randn(8, 128, generator=generator, dtype=torch.bfloat16).cuda()
    torch.testing.assert_close(actual(x), reference(x), atol=0, rtol=0)


@pytest.mark.cpu_only
def test_checkpoint_lazy_scalar_materialization(tmp_path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    expected = {
        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "input_scale": torch.tensor(0.01),
    }
    path = tmp_path / "scalar.safetensors"
    save_file(expected, path)
    module = torch.nn.Module()
    for name, tensor in expected.items():
        module.register_parameter(
            name, torch.nn.Parameter(torch.empty_like(tensor), requires_grad=False)
        )
    with safe_open(path, framework="pt") as checkpoint:
        weights = {key: checkpoint.get_slice(key) for key in checkpoint.keys()}
        Glm5NextForCausalLM._fill_module(
            None,
            module,
            "scalar",
            "",
            [(key, key) for key in weights],
            weights,
            torch.device("cpu"),
        )
    for name, tensor in expected.items():
        torch.testing.assert_close(getattr(module, name), tensor, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_nvfp4_moe_loader_collects_expert_tensors() -> None:
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    owner = torch.nn.Module()
    owner.mlp = torch.nn.Module()
    owner.mlp.experts = experts = torch.nn.Module()
    # This EP rank owns experts 0 and 2 of 4.
    experts.num_experts = 4
    experts.initial_local_expert_ids = [0, 2]
    experts.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
    experts.load_weights = Mock()
    labels = ("weight", "weight_scale", "weight_scale_2", "input_scale")
    prefix = "model.layers.3."
    weights = {
        f"{prefix}mlp.experts.{expert}.{proj}.{label}": torch.tensor(float(expert))
        for expert in range(4)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for label in labels
    }
    entries = [(key, key) for key in weights]
    Glm5NextForCausalLM._fill_module(None, owner, 3, prefix, entries, weights, torch.device("cpu"))
    (loaded,), _ = experts.load_weights.call_args
    proj_to_w = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
    # Weights come from local experts only; input_scale comes from every
    # expert so each rank reduces the same layer-wide activation scale.
    expected = {
        f"{expert}.{proj_to_w[proj]}.{label}": weights[
            f"{prefix}mlp.experts.{expert}.{proj}.{label}"
        ]
        for expert in range(4)
        for proj in proj_to_w
        for label in labels
        if expert in (0, 2) or label == "input_scale"
    }
    assert loaded == [expected]

    # A missing expert tensor fails with the collected and expected counts.
    del weights[f"{prefix}mlp.experts.1.down_proj.input_scale"]
    entries = [(key, key) for key in weights]
    with pytest.raises(ValueError, match="collected 29 expert tensors, expected 30"):
        Glm5NextForCausalLM._fill_module(
            None, owner, 3, prefix, entries, weights, torch.device("cpu")
        )


@pytest.mark.cpu_only
def test_nvfp4_excluded_layer_keeps_experts_unquantized(monkeypatch) -> None:
    import importlib

    from tensorrt_llm._torch.models.modeling_glm5_next import Glm5NextMoE
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    # The package re-exports the create_moe function under the submodule's name.
    create_moe_module = importlib.import_module("tensorrt_llm._torch.moe.fused_moe.create_moe")
    monkeypatch.setattr(linear, "get_sm_version", lambda: 100)
    expert_quant = {}

    def fake_create_moe(*, layer_idx, override_quant_config, **_):
        expert_quant[layer_idx] = override_quant_config
        return torch.nn.Module()

    monkeypatch.setattr(create_moe_module, "create_moe", fake_create_moe)
    text = PretrainedConfig(
        hidden_size=128,
        moe_intermediate_size=256,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        norm_topk_prob=True,
        swiglu_limit=10.0,
    )
    # Layer 1 is excluded with the text-runtime name the model rewrites
    # checkpoint exclusions to.
    config = ModelConfig(
        pretrained_config=text,
        moe_backend="CUTLASS",
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.NVFP4, group_size=16, exclude_modules=["model.layers.1.*"]
        ),
    )
    for layer_idx in (0, 1):
        Glm5NextMoE(text, config, layer_idx)
    assert expert_quant[0].quant_algo == QuantAlgo.NVFP4
    assert expert_quant[1].quant_algo is None


@pytest.mark.cpu_only
def test_text_quant_config_renames_checkpoint_exclusions() -> None:
    from tensorrt_llm._torch.models.modeling_glm5_next import glm5_next_text_quant_config
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    checkpoint_exclusions = [
        "lm_head",
        "model.language_model.layers.3.self_attn*",
        "model.language_model.layers.45*",
        "model.visual*",
    ]
    config = ModelConfig(
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.NVFP4, group_size=16, exclude_modules=list(checkpoint_exclusions)
        )
    )
    quant = glm5_next_text_quant_config(config).quant_config
    assert quant.exclude_modules == [
        "lm_head",
        "model.layers.3.self_attn*",
        "model.layers.45*",
        "model.visual*",
    ]
    assert config.quant_config.exclude_modules == checkpoint_exclusions
    unquantized = ModelConfig(quant_config=QuantConfig())
    assert glm5_next_text_quant_config(unquantized) is unquantized


class _ReplicatedFusionOwner(torch.nn.Module):
    """An owner whose ``fused`` Linear concatenates two checkpoint projections."""

    FUSED_LINEARS = (("fused", ("first", "second")),)


@pytest.mark.cpu_only
def test_nvfp4_replicated_fusion_is_rejected(monkeypatch) -> None:
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    monkeypatch.setattr(linear, "get_sm_version", lambda: 100)
    owner = _ReplicatedFusionOwner()
    owner.fused = linear.Linear(
        128,
        256,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        skip_create_weights_in_init=True,
        reduce_output=False,
    )
    weights = {}
    for name in ("first", "second"):
        weights[f"{name}.weight"] = torch.zeros(128, 64, dtype=torch.uint8)
        weights[f"{name}.weight_scale"] = torch.ones(128, 8, dtype=torch.float8_e4m3fn)
        weights[f"{name}.weight_scale_2"] = torch.tensor(0.02)
        weights[f"{name}.input_scale"] = torch.tensor(0.01)
    with patch.object(owner.fused, "load_weights") as load:
        with pytest.raises(ValueError, match="cannot fuse NVFP4 projections into 'fused'"):
            Glm5NextForCausalLM._fill_module(
                None,
                owner,
                "replicated",
                "",
                [(key, key) for key in weights],
                weights,
                torch.device("cpu"),
            )
        load.assert_not_called()


@pytest.mark.cpu_only
def test_nvfp4_loader_rejects_missing_scales(monkeypatch) -> None:
    from tensorrt_llm._torch.modules import linear
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    monkeypatch.setattr(linear, "get_sm_version", lambda: 100)
    projection = linear.Linear(
        128,
        128,
        bias=False,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16),
        skip_create_weights_in_init=True,
        reduce_output=False,
    )
    weights = {
        "weight": torch.zeros(128, 64, dtype=torch.uint8),
        "weight_scale": torch.ones(128, 8, dtype=torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(0.02),
        "input_scale": torch.tensor(0.01),
    }
    missing = "weight_scale_2"
    del weights[missing]
    with patch.object(projection, "load_weights") as load:
        with pytest.raises(ValueError, match=f"NVFP4 projection .*missing.*{missing}"):
            Glm5NextForCausalLM._fill_module(
                None,
                projection,
                "projection",
                "",
                [(key, key) for key in weights],
                weights,
                torch.device("cpu"),
            )
        load.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("route", ["valid", "py_mamba", "manager_preference", "v1", "cpp", "ucx"])
def test_cache_manager_routing_guards(route, monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import Glm5NextCacheManager
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm.llmapi import CacheTransceiverConfig, KvCacheConfig

    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    if route == "py_mamba":
        monkeypatch.setenv("TRTLLM_USE_PY_MAMBA", "1")
    if route == "manager_preference":
        monkeypatch.setenv("TLLM_MAMBA_MANAGER_PREFERENCE", "MIXED")
    config = ModelConfig(pretrained_config=_config())
    kv = KvCacheConfig(use_kv_cache_manager_v2=route != "v1")
    transceiver = CacheTransceiverConfig(
        backend="UCX" if route == "ucx" else "NIXL",
        transceiver_runtime="CPP" if route == "cpp" else "PYTHON",
    )
    if route == "valid":
        assert get_kv_cache_manager_cls(config, kv) is Glm5NextCacheManager
        assert get_kv_cache_manager_cls(config, kv, True, transceiver) is Glm5NextCacheManager
    else:
        with pytest.raises(ValueError, match="Glm5NextVLM .* KV cache manager V2"):
            get_kv_cache_manager_cls(config, kv, True, transceiver)


@pytest.mark.cpu_only
@pytest.mark.parametrize("model_cls", [Glm5NextForCausalLM, Glm5NextVLM])
def test_explicit_kv_cache_manager_v1_is_rejected_at_load(model_cls):
    from tensorrt_llm.llmapi import KvCacheConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import _resolve_kv_cache_manager_v2_auto

    args = TorchLlmArgs(
        model="/tmp/dummy_model", kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=False)
    )
    with pytest.raises(ValueError, match=f"{model_cls.__name__} requires KV cache manager v2"):
        _resolve_kv_cache_manager_v2_auto(args, model_cls, _config())


@pytest.mark.cpu_only
@pytest.mark.parametrize("fp8_kv_cache", [False, True], ids=["bf16-kv", "fp8-kv"])
@pytest.mark.parametrize(
    "verify_kernel", [None, True, False], ids=["no-mtp", "fused-mtp", "sequential-mtp"]
)
def test_kv_cache_dtype_reaches_manager_construction(fp8_kv_cache, verify_kernel):
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool import Glm5NextCacheManager
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KDAReplayState
    from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi import KvCacheConfig, MTPDecodingConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization import QuantAlgo

    spec_config = MTPDecodingConfig(max_draft_len=3) if verify_kernel is not None else None
    config = ModelConfig(
        pretrained_config=_config().text_config,
        spec_config=spec_config,
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
            kv_cache_quant_algo=QuantAlgo.FP8 if fp8_kv_cache else None,
        ),
    )

    allocate = Mock(return_value=None)

    with (
        patch.object(MambaHybridCacheManagerV2, "__init__", allocate),
        patch(
            "tensorrt_llm._torch.modules.kimi_kda._kda_kernels.is_kda_mtp_verify_available",
            return_value=verify_kernel is True,
        ),
    ):
        manager = _create_kv_cache_manager(
            model_engine=None,
            kv_cache_manager_cls=Glm5NextCacheManager,
            model_config=config,
            mapping=Mapping(),
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, enable_block_reuse=False),
            tokens_per_block=32,
            max_seq_len=128,
            max_batch_size=1,
            spec_config=spec_config,
            sparse_attention_config=None,
            max_num_tokens=64,
            max_beam_width=1,
            kv_connector_manager=None,
            dtype=torch.bfloat16,
            is_draft=False,
        )
    allocate.assert_called_once()
    assert allocate.call_args.kwargs["dtype"] == (DataType.FP8 if fp8_kv_cache else DataType.BF16)
    assert allocate.call_args.kwargs["conv_state_layout"] == "q_k_v"
    # The sparse MLA layers keep one key-only head of the latent width (kv_lora_rank 512, no
    # RoPE part); an indexer row holds three fields of index_head_dim 128.
    assert allocate.call_args.kwargs["kv_cache_type"] == CacheTypeCpp.SELFKONLY
    assert allocate.call_args.kwargs["num_kv_heads"] == 1
    assert allocate.call_args.kwargs["head_dim"] == 512
    assert isinstance(manager, Glm5NextCacheManager)
    assert manager.index_state_dim == 384
    assert manager._requested_num_spec is None
    manager.spec_config = spec_config
    manager._state_layout = SimpleNamespace(
        spec_config=spec_config,
        mamba_pp_layers=(),
        ssm_state_shape=(16, 128, 128),
        conv_state_shape=(16 * 128 * 3, 3),
        conv_state_layout="q_k_v",
        conv_section_dims=(),
    )
    with patch(
        "tensorrt_llm._torch.modules.kimi_kda._kda_kernels.is_kda_mtp_verify_available",
        return_value=verify_kernel is True,
    ):
        state = manager._initialize_spec_state()
    from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
        KDAIntermediateState,
        KDAVerifyMode,
    )

    assert manager.kda_verify_mode is (
        KDAVerifyMode.FUSED_REPLAY if verify_kernel is True else KDAVerifyMode.INTERMEDIATE
    )
    if verify_kernel is True:
        assert isinstance(state, KDAReplayState)
        assert state.num_speculative_tokens == 3
    else:
        assert isinstance(state, KDAIntermediateState)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("deferred", [False, True])
def test_encoder_only_factory_materializes_attention_weights(deferred):
    from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextVisionModel

    config = _config()
    config.architectures = ["Glm5NextForConditionalGeneration"]
    model_config = ModelConfig(
        pretrained_config=config, mm_encoder_only=True, skip_create_weights_in_init=deferred
    )
    with torch.device("meta"):
        encoder = AutoModelForCausalLM.from_config(model_config)
    assert isinstance(encoder, Glm5NextVisionModelBase)
    assert isinstance(encoder.visual, Glm5NextVisionModel)
    for block in encoder.visual.blocks:
        for projection in (block.attn.qkv_proj, block.attn.o_proj, block.mlp.down_proj):
            assert projection._weights_created
            assert projection.weight is not None
        # Vision attention stays out of the registry the decoder's custom op reads.
        assert not block.attn.register_to_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kda_shards_preserve_fp32_gate_parameters():
    config = _config().text_config
    full_bias = torch.arange(64 * 128, dtype=torch.float32)
    full_log = torch.arange(64, dtype=torch.float32)
    biases, logs = [], []
    with patch("tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer.AllReduce"):
        for rank in range(4):
            layer = Glm5NextLinearAttention(
                config, 0, mapping=Mapping(world_size=4, tp_size=4, rank=rank)
            )
            assert not layer.use_full_rank_gate
            assert layer.A_log.shape == (16,)
            assert layer.dt_bias.shape == (16 * 128,)
            assert layer.A_log.dtype == layer.dt_bias.dtype == torch.float32
            biases.append(layer.shard_checkpoint_tensor("dt_bias", full_bias))
            logs.append(layer.shard_checkpoint_tensor("A_log", full_log))
    assert "use_full_rank_gate" not in config.linear_attn_config
    torch.testing.assert_close(torch.cat(biases), full_bias)
    torch.testing.assert_close(torch.cat(logs), full_log)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("encoder_cuda_graph", [False, True], ids=["eager", "cuda-graph"])
@torch.inference_mode()
def test_vision_attention_dp_is_local_and_matches_single_rank(encoder_cuda_graph: bool) -> None:
    config = _config()
    reference = Glm5NextVisionModelBase(ModelConfig(pretrained_config=config)).cuda().eval()
    reference.visual.setup_attn_metadata(max_num_tokens=128)
    torch.manual_seed(7)
    for parameter in reference.parameters():
        parameter.normal_(0, 0.05)
    multimodal_config = (
        MultimodalConfig(
            encoder_cuda_graph={
                "image": MultimodalEncoderCudaGraphConfig(buckets=[(16, 1), (32, 1)])
            }
        )
        if encoder_cuda_graph
        else None
    )

    # Rank 0 has no image; the other ranks see different token counts and
    # pixels. Any TP collective on the encoder path is an error, even when
    # another rank has no encoder work at all.
    def local_allreduce(**kwargs):
        assert kwargs["mapping"].tp_size == 1, "vision must not reduce across DP ranks"
        return AllReduce(**kwargs)

    with patch("tensorrt_llm._torch.distributed.AllReduce", side_effect=local_allreduce):
        for rank, width in enumerate((0, 4, 6, 8)):
            mapping = Mapping(world_size=4, tp_size=4, rank=rank, enable_attention_dp=True)
            local = (
                Glm5NextVisionModelBase(
                    ModelConfig(
                        pretrained_config=config,
                        mapping=mapping,
                        multimodal_config=multimodal_config,
                    )
                )
                .cuda()
                .eval()
            )
            local.load_state_dict(reference.state_dict())
            local.visual.setup_attn_metadata(max_num_tokens=128)
            setup_mm_encoder_cuda_graphs(local)
            if not width:
                continue
            pixels = torch.randn(4 * width, 3 * 2 * 2 * 2, device="cuda", dtype=torch.bfloat16)
            grid = torch.tensor([[1, 4, width]])
            expected = reference.encode_batched(pixels, grid)
            with patch.object(
                local.visual, "_run_blocks_eager", wraps=local.visual._run_blocks_eager
            ) as eager_blocks:
                actual = local.encode_batched(pixels, grid)
            if encoder_cuda_graph:
                eager_blocks.assert_not_called()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("temporal_groups", [1, 3], ids=["image", "video"])
@torch.inference_mode()
def test_vision_weights_and_features_match_hf(temporal_groups):
    hf_module = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    Glm5NextVisionModel = hf_module.Glm5NextVisionModel

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import _flatten_video_grid_thw

    torch.manual_seed(11)
    config = _config()
    config.vision_config = hf_module.Glm5NextVisionConfig.from_dict(config.vision_config.to_dict())
    hf = Glm5NextVisionModel(config.vision_config).to(device="cuda", dtype=torch.bfloat16).eval()
    runtime = Glm5NextVisionModelBase(ModelConfig(pretrained_config=config)).cuda().eval()
    runtime.visual.setup_attn_metadata(max_num_tokens=128)
    weights = {"model.visual." + name: tensor for name, tensor in hf.state_dict().items()}
    runtime.load_weights(weights)
    pixels = torch.randn(
        temporal_groups * 4 * 6, 3 * 2 * 2 * 2, device="cuda", dtype=torch.bfloat16
    )
    grid = torch.tensor([[temporal_groups, 4, 6]])
    flat_grid = _flatten_video_grid_thw(grid)
    expected = hf(pixels, grid_thw=flat_grid.cuda()).pooler_output
    actual = runtime.encode_batched(pixels, flat_grid)
    assert actual.shape == (temporal_groups * 6, config.vision_config.out_hidden_size)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    )
    relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(
        1e-12
    )
    assert cosine > 0.999
    assert relative_l2 < 0.03


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 10,
    reason="requires Blackwell sparse MLA",
)
@torch.no_grad()
def test_sparse_prefill_continuation_preserves_partial_pools():
    """A chunk boundary inside a k-pool preserves both cached state and attention outputs."""
    torch.manual_seed(17)
    layer = Glm5NextSparseAttention(_config().text_config, 1).cuda().eval()
    for parameter in layer.parameters():
        parameter.normal_(0, 0.05)
    hidden = torch.randn(13, 256, device="cuda", dtype=torch.bfloat16)
    hidden[:5] += 1
    tables = torch.zeros(1, 256, device="cuda", dtype=torch.long)
    tables[0, :2] = torch.tensor([2, 0], device="cuda")

    def run(lengths, discard_prefix=False):
        latent = torch.zeros(4, 8, 1, layer.kv_lora_rank, device="cuda", dtype=torch.bfloat16)
        index = torch.zeros(
            4, 8, 1, layer.indexer.cache_state_dim, device="cuda", dtype=torch.bfloat16
        )
        manager = SimpleNamespace(
            tokens_per_block=8,
            get_latent_state_buffer=lambda _: latent,
            get_index_state_buffer=lambda _: index,
        )
        outputs = []
        cached = 0
        prepared = object.__new__(Glm5NextMamba2Metadata)
        prepared.glm_block_tables = tables
        for length in lengths:
            if cached and discard_prefix:
                latent.zero_()
                index.zero_()
            metadata = SimpleNamespace(
                kv_cache_manager=manager,
                seq_lens=torch.tensor([length]),
                num_contexts=1,
                kv_lens_cuda=torch.tensor([cached + length], device="cuda", dtype=torch.int32),
                mamba_metadata=prepared,
            )
            outputs.append(
                layer.forward_prefill(
                    hidden[cached : cached + length], [0, length], [cached], metadata
                )
            )
            cached += length
        return torch.cat(outputs), latent, index

    reference, latent, index = run([13])
    actual, chunked_latent, chunked_index = run([5, 8])
    torch.testing.assert_close(chunked_latent, latent, rtol=0.02, atol=1e-3)
    torch.testing.assert_close(chunked_index, index, rtol=0.02, atol=1e-3)
    relative_l2 = (actual.float() - reference.float()).norm() / reference.float().norm()
    assert relative_l2 < 0.03
    # Negative control: this gate must detect losing the previous chunk.
    broken, _, _ = run([5, 8], discard_prefix=True)
    broken_l2 = (broken.float() - reference.float()).norm() / reference.float().norm()
    assert broken_l2 > 0.03


@pytest.mark.cpu_only
def test_sparse_prefill_bounds_pool_scoring_by_largest_visible_length():
    """forward_prefill bounds pool scoring by the largest cached + new length.

    Request 0 continues a cached prefix with a shorter chunk than request 1, so a
    bound that ignored cached tokens would hide visible pools from top-k.
    """
    cu_seqlens, cached_lens = [0, 10, 70], [100, 0]
    tokens, heads, head_dim = cu_seqlens[-1], 2, 4
    select = Mock(return_value=torch.zeros(tokens, 8))
    attention = SimpleNamespace(
        indexer=SimpleNamespace(index_kpool=4, index_kpool_compress_ape=None),
        attn_backend=Mock(),
        _project_attention_and_indexer=Mock(
            return_value=(torch.zeros(tokens, 3), None, None, None)
        ),
        q_b_proj=lambda x: torch.zeros(x.shape[0], heads * head_dim),
        num_heads=heads,
        qk_head_dim=head_dim,
        _select_and_attend_paged=select,
    )
    Glm5NextSparseAttention.forward_prefill(
        attention, torch.zeros(tokens, 8), cu_seqlens, cached_lens, SimpleNamespace()
    )
    select.assert_called_once()
    visible = select.call_args.args[3]
    max_visible = select.call_args.kwargs["max_visible"]
    assert isinstance(max_visible, int)
    assert max_visible == int(visible.max()) == 110


@pytest.mark.cpu_only
@pytest.mark.parametrize("tokens_per_request", [1, 4], ids=["decode", "verify"])
@pytest.mark.parametrize("attention_dp", [False, True], ids=["tp", "attention-dp"])
@pytest.mark.parametrize("layer_kind", ["decoder", "mtp"])
def test_mixed_batches_keep_one_full_batch_moe_call(
    tokens_per_request: int, attention_dp: bool, layer_kind: str
) -> None:
    # ADP ranks may have different phase mixes, but must issue one MoE call
    # per layer. TP attention must reduce its output once for the full batch.
    batches = [(3, 1), (3, 0), (0, 1), (2, 1)]
    counts = [
        context_tokens + generations * tokens_per_request for context_tokens, generations in batches
    ]
    for rank, (context_tokens, generations) in enumerate(batches):
        mapping = Mapping(
            world_size=4, tp_size=4, moe_ep_size=4, rank=rank, enable_attention_dp=attention_dp
        )
        contexts = int(context_tokens > 0)
        metadata = SimpleNamespace(all_rank_num_tokens=counts)
        context = Glm5NextRuntimeContext(
            num_contexts=contexts,
            num_ctx_tokens=context_tokens,
            num_generations=generations,
            ctx_cu_seqlens=[0, context_tokens] if contexts else [0],
            cached_lens=[0] * contexts + [1] * generations,
            kv_lens=torch.tensor(
                ([context_tokens] if contexts else [])
                + ([1 + tokens_per_request] if generations else [])
            ),
            metadata=metadata,
            gen_tokens_per_request=tokens_per_request,
        )
        hidden = torch.arange(counts[rank] * 4 * 8, dtype=torch.float32).view(-1, 4, 8)
        reduction = Mock(side_effect=lambda value: value)
        attention = torch.nn.Module()
        attention.tp_all_reduce = reduction if glm5_next_tp_reduces(mapping) else None

        def attend(x, *args, reduce=True, **kwargs):
            return attention.tp_all_reduce(x) if reduce and attention.tp_all_reduce else x

        for phase in ("prefill", "decode", "verify"):
            implementation = MethodType(
                getattr(Glm5NextSparseAttention, f"forward_{phase}"), attention
            )
            setattr(
                attention,
                f"forward_{phase}",
                create_autospec(implementation, side_effect=attend),
            )
        attention.forward = MethodType(Glm5NextSparseAttention.forward, attention)
        attention._forward_phases = MethodType(Glm5NextSparseAttention._forward_phases, attention)
        connection = SimpleNamespace(
            pre_mapping=lambda streams: (None, None, streams.mean(dim=1)),
            post_mapping=lambda output, residual, post, comb: residual + output.unsqueeze(1),
        )
        layer = SimpleNamespace(
            attention_type="deepseek_sparse_attention",
            layer_idx=1,
            mlp_type=SPARSE_MLP,
            self_attn=attention,
            hc_attn=connection,
            hc_ffn=connection,
            input_layernorm=torch.nn.Identity(),
            post_attention_layernorm=torch.nn.Identity(),
            mlp=Mock(side_effect=lambda x, all_rank_num_tokens: x),
        )
        if layer_kind == "decoder":
            attn_input = hidden.mean(dim=1)
            layer.run_mlp = MethodType(Glm5NextDecoderLayer.run_mlp, layer)
            result = Glm5NextDecoderLayer.forward(layer, hidden_states=hidden, runtime_ctx=context)
            expected = hidden + attn_input.unsqueeze(1)
            expected = expected + expected.mean(dim=1, keepdim=True)
        else:
            hidden = hidden.mean(dim=1)
            input_ids = torch.arange(hidden.shape[0])
            embed_tokens = torch.nn.Embedding(hidden.shape[0], 8)
            layer.enorm = layer.hnorm = torch.nn.Identity()
            layer.model_config = SimpleNamespace(mapping=mapping)
            layer.eh_proj = torch.nn.Linear(16 if attention_dp else 4, 8, bias=False)
            layer.shared_head = SimpleNamespace(norm=torch.nn.Identity())
            projected_input = torch.cat([embed_tokens(input_ids), hidden], dim=-1)
            if not attention_dp:
                projected_input = projected_input.chunk(mapping.tp_size, dim=-1)[mapping.tp_rank]
            attn_input = layer.eh_proj(projected_input)
            with patch(
                "tensorrt_llm._torch.models.modeling_glm5_next.build_glm5_next_runtime_context",
                return_value=context,
            ):
                result = Glm5NextMTP.forward(layer, input_ids, None, hidden, embed_tokens, metadata)
            expected = 4 * attn_input
        torch.testing.assert_close(result, expected)
        if attention_dp:
            reduction.assert_not_called()
        else:
            reduction.assert_called_once()
            torch.testing.assert_close(reduction.call_args.args[0], attn_input)
        layer.mlp.assert_called_once()
        mlp_tokens, all_rank_num_tokens = layer.mlp.call_args.args
        assert mlp_tokens.shape[0] == counts[rank]
        assert all_rank_num_tokens is counts
        if contexts:
            attention.forward_prefill.assert_called_once()
            torch.testing.assert_close(
                attention.forward_prefill.call_args.args[0], attn_input[:context_tokens]
            )
        else:
            attention.forward_prefill.assert_not_called()
        generation = (
            attention.forward_decode if tokens_per_request == 1 else attention.forward_verify
        )
        if generations:
            generation.assert_called_once()
            assert generation.call_args.kwargs["metadata"] is metadata
            torch.testing.assert_close(generation.call_args.args[0], attn_input[context_tokens:])
            if contexts:
                assert generation.call_args.kwargs["reduce"] is False
            if tokens_per_request > 1:
                assert generation.call_args.kwargs["tokens_per_request"] == tokens_per_request
        else:
            generation.assert_not_called()
        other = attention.forward_decode if tokens_per_request > 1 else attention.forward_verify
        other.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("generation_phase", ["decode", "verify"])
@pytest.mark.parametrize("reduce_output", [False, True], ids=["attention-dp", "tp"])
def test_packed_attention_splits_phases_and_reduces_once(generation_phase, reduce_output):
    gen_tokens = 4 if generation_phase == "verify" else 1
    hidden = torch.randn(3 + gen_tokens, 8)
    ctx = torch.zeros(3, 8)
    gen = torch.ones(gen_tokens, 8)
    reduction = Mock(side_effect=lambda value: value + 10) if reduce_output else None
    attention = SimpleNamespace(
        forward_prefill=Mock(return_value=ctx),
        forward_decode=Mock(return_value=gen),
        forward_verify=Mock(return_value=gen),
        tp_all_reduce=reduction,
    )
    attention._forward_phases = MethodType(Glm5NextSparseAttention._forward_phases, attention)
    metadata = SimpleNamespace()
    context = Glm5NextRuntimeContext(
        num_contexts=1,
        num_ctx_tokens=3,
        num_generations=1,
        ctx_cu_seqlens=[0, 3],
        cached_lens=[0, 8],
        kv_lens=torch.tensor([3, 8 + gen_tokens]),
        metadata=metadata,
        gen_tokens_per_request=gen_tokens,
    )
    result = Glm5NextSparseAttention.forward(attention, hidden, metadata, runtime_ctx=context)
    expected = torch.cat([ctx, gen]) + (10 if reduce_output else 0)
    torch.testing.assert_close(result, expected)
    attention.forward_prefill.assert_called_once()
    assert attention.forward_prefill.call_args.kwargs["reduce"] is False
    selected = getattr(attention, "forward_" + generation_phase)
    selected.assert_called_once()
    assert selected.call_args.kwargs["reduce"] is False
    torch.testing.assert_close(selected.call_args.args[0], hidden[3:])
    other = attention.forward_decode if generation_phase == "verify" else attention.forward_verify
    other.assert_not_called()
    if reduction is not None:
        reduction.assert_called_once()


@pytest.mark.cpu_only
def test_indexer_topk_without_cute_dsl(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch import cute_dsl_utils
    from tensorrt_llm._torch.models.modeling_glm5_next import Glm5NextIndexer

    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", False)
    with torch.device("meta"):
        indexer = Glm5NextIndexer(_config().text_config, layer_idx=0)
    scores = torch.arange(520, dtype=torch.float32).repeat(3, 1)
    lengths = torch.tensor([0, 3, 513], dtype=torch.int32)
    selected = torch.empty(3, indexer.select_k, dtype=torch.int32)
    # GLM calls this entry for both packed prefill rows and generation rows.
    indexer.pool_top_k(
        scores, selected, is_prefill=False, sequence_lengths=lengths, scan_lengths=lengths
    )
    for row, count in enumerate(lengths.tolist()):
        valid = selected[row][selected[row] >= 0].sort().values
        expected = torch.arange(max(0, count - indexer.select_k), count, dtype=torch.int32)
        assert torch.equal(valid, expected)
        assert int((selected[row] == -1).sum()) == indexer.select_k - min(count, indexer.select_k)


@pytest.mark.cpu_only
def test_breakable_graph_registry_keys_are_unique():
    from tensorrt_llm._torch.models import modeling_glm5_next as glm

    model_config = SimpleNamespace(extra_attrs={})
    first, second = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    keys = [
        glm._register_graph_layer(model_config, "glm5_sparse_layers", 3, module)
        for module in (first, second)
    ]
    layers = model_config.extra_attrs["glm5_sparse_layers"]
    assert keys == ["3", "3_0"]
    assert layers["3"]() is first and layers["3_0"]() is second


@pytest.mark.cpu_only
def test_sparse_attention_graph_op_fills_live_rows_and_zeros_padding(monkeypatch):
    from tensorrt_llm._torch.models import modeling_glm5_next as glm
    from tensorrt_llm._torch.utils import model_extra_attrs

    class _Layer:
        def _forward_phases(self, hidden_states, ctx):
            assert ctx == "ctx" and hidden_states.shape[0] == 3
            return hidden_states * 2

    layer = _Layer()
    metadata = SimpleNamespace(num_tokens=3)
    monkeypatch.setattr(glm, "build_glm5_next_runtime_context", lambda m: "ctx")
    hidden = torch.arange(20, dtype=torch.float32).view(5, 4)
    output = torch.full((5, 4), float("nan"))
    attrs = {
        "attention_metadata": lambda: metadata,
        "glm5_sparse_layers": {"7": lambda: layer},
    }
    with model_extra_attrs(attrs):
        glm.glm5_sparse_attention_inplace(hidden, "7", output)
    torch.testing.assert_close(output[:3], hidden[:3] * 2)
    assert torch.equal(output[3:], torch.zeros(2, 4))


@pytest.mark.cpu_only
@pytest.mark.parametrize("attention_dp", [True, False], ids=["attention-dp", "tp"])
@pytest.mark.parametrize("live_rows", [3, 0, 16], ids=["trimmed", "no-live-rows", "untrimmed"])
def test_moe_dispatches_the_row_count_announced_to_attention_dp_peers(attention_dp, live_rows):
    # An eager pass over a prefill-graph-padded batch runs only its live rows,
    # while every attention-DP peer sizes the MoE dispatch from the padded
    # count in all_rank_num_tokens. Rank 1 announced 16 rows.
    all_rank_num_tokens = [32, 16, 32, 32]
    hidden = torch.randn(live_rows, 8)
    experts = Mock(side_effect=lambda flat, logits, all_rank_num_tokens: 2 * flat)
    moe = SimpleNamespace(
        hidden_size=8,
        use_dp=attention_dp,
        mapping=Mapping(world_size=4, tp_size=4, rank=1, enable_attention_dp=attention_dp),
        gate=lambda flat: flat,
        experts=experts,
        shared_experts=lambda flat: flat,
        shared_expert_start=None,
        shared_expert_done=None,
        shared_expert_stream=None,
        moe_all_reduce=None,
    )
    out = Glm5NextMoE.forward(moe, hidden, all_rank_num_tokens)
    dispatched = experts.call_args.args[0]
    if attention_dp:
        assert dispatched.shape == (16, 8)
        assert experts.call_args.kwargs["all_rank_num_tokens"] is all_rank_num_tokens
        assert not dispatched[live_rows:].any()
    else:
        assert dispatched.shape == (live_rows, 8)
        assert experts.call_args.kwargs["all_rank_num_tokens"] is None
    torch.testing.assert_close(dispatched[:live_rows], hidden)
    torch.testing.assert_close(out, 3 * hidden)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kda_layers_resolve_through_the_shared_breakable_graph_registry(monkeypatch):
    """GLM KDA layers register with the shared mixer's ``kda_layers`` registry,
    and inside a breakable graph the mixer's eager core op finds them there."""
    from tensorrt_llm._torch.attention.backends import AttentionMetadata
    from tensorrt_llm._torch.modules.kimi_kda import kimi_kda_mixer
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph
    from tensorrt_llm._torch.utils import model_extra_attrs

    config = _config().text_config
    model_config = SimpleNamespace(extra_attrs={})
    with patch("tensorrt_llm._torch.modules.kimi_kda.kimi_kda_mixer.AllReduce"):
        # The second layer 0 stands for a draft layer reusing a target index.
        layers = [
            Glm5NextLinearAttention(config, idx, model_config=model_config) for idx in (0, 0, 1)
        ]
        unregistered = Glm5NextLinearAttention(config, 0)
    registry = model_config.extra_attrs["kda_layers"]
    assert [layer.layer_idx_str for layer in layers] == ["0", "0_0", "1"]
    assert all(layer.register_to_config for layer in layers)
    assert not unregistered.register_to_config
    assert {key: ref() for key, ref in registry.items()} == {
        layer.layer_idx_str: layer for layer in layers
    }

    num_tokens = 3
    metadata = Mock(spec=AttentionMetadata, num_tokens=num_tokens)
    calls = []

    def forward_impl(layer):
        def run(hidden_states, attn_metadata, output=None, prequantized_input=None):
            calls.append((layer, attn_metadata, output))
            output.fill_(1)
            return output

        return run

    for layer in layers:
        monkeypatch.setattr(layer, "_forward_impl", forward_impl(layer))
        monkeypatch.setattr(layer, "_project_output", lambda core: core)
    hidden = torch.zeros(num_tokens + 1, config.hidden_size, dtype=torch.bfloat16, device="cuda")
    attrs = {"attention_metadata": lambda: metadata, "kda_layers": registry}
    with model_extra_attrs(attrs), enable_breakable_cuda_graph():
        for layer in layers:
            assert kimi_kda_mixer._extract_kda_extra_attrs(layer.layer_idx_str) == (
                metadata,
                layer,
            )
            # The forward's metadata argument is unused: the op reads the live one.
            core = layer(hidden, None)
            assert core.shape == (num_tokens + 1, layer.num_heads, layer.head_dim)
            assert torch.equal(core[:num_tokens], torch.ones_like(core[:num_tokens]))
            assert not core[num_tokens:].any()
    assert [(layer, meta) for layer, meta, _ in calls] == [(layer, metadata) for layer in layers]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_attention_breakable_graph_replays_live_rows_of_padded_batches(monkeypatch):
    """Capture the sparse-attention break in a padded bucket, then replay it for
    other live row counts: the layer sees only the live rows of the current
    metadata, its result reaches the next graph segment, and padding is zero."""
    from tensorrt_llm._torch.models import modeling_glm5_next as glm
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        enable_breakable_cuda_graph,
    )
    from tensorrt_llm._torch.utils import model_extra_attrs

    bucket, hidden_size = 16, 32
    torch.manual_seed(0)
    weight = torch.randn(hidden_size, hidden_size, device="cuda")

    class _SparseLayer(torch.nn.Module):
        """Glm5NextSparseAttention.forward over a stand-in for the phase split."""

        forward = Glm5NextSparseAttention.forward

        def __init__(self):
            super().__init__()
            self.hidden_size = hidden_size
            self.tp_all_reduce = None
            self.rows_seen = []

        def _forward_phases(self, hidden_states, ctx):
            assert hidden_states.shape[0] == ctx.num_tokens
            self.rows_seen.append(hidden_states.clone())
            # A metadata-dependent term: replays must read the current metadata.
            return hidden_states @ weight + ctx.offset

    model_config = SimpleNamespace(extra_attrs={})
    layer = _SparseLayer()
    layer._graph_key = glm._register_graph_layer(model_config, "glm5_sparse_layers", 5, layer)
    monkeypatch.setattr(glm, "build_glm5_next_runtime_context", lambda metadata: metadata)
    current = {}
    attrs = {
        "attention_metadata": lambda: current["metadata"],
        "glm5_sparse_layers": model_config.extra_attrs["glm5_sparse_layers"],
    }
    graph_input = torch.zeros(bucket, hidden_size, device="cuda")
    graph_output = torch.zeros(bucket, hidden_size, device="cuda")

    def body():
        # Graph segment, eager break (the layer), graph segment.
        attention_input = graph_input * 2
        graph_output.copy_(layer(attention_input, None) + 1)

    def set_batch(num_tokens, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        graph_input.copy_(torch.randn(graph_input.shape, generator=gen, device="cuda"))
        graph_input[num_tokens:] = float("nan")  # padding rows hold garbage
        current["metadata"] = SimpleNamespace(num_tokens=num_tokens, offset=float(seed))

    graph = BreakableCUDAGraph()
    stream = torch.cuda.Stream()
    with model_extra_attrs(attrs):
        set_batch(10, seed=1)
        stream.wait_stream(torch.cuda.current_stream())
        with enable_breakable_cuda_graph(), BreakableCUDAGraphCapture(graph, stream=stream):
            body()
        torch.cuda.synchronize()
        assert graph.num_breaks == 1

        for num_tokens, seed in ((7, 2), (13, 3), (bucket, 4)):
            set_batch(num_tokens, seed)
            live = graph_input[:num_tokens] * 2
            expected = live @ weight + float(seed) + 1
            graph_output.fill_(float("nan"))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), enable_breakable_cuda_graph():
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            assert torch.equal(layer.rows_seen[-1], live)
            torch.testing.assert_close(graph_output[:num_tokens], expected)
            # Zeroed attention output plus the next segment's + 1.
            assert torch.equal(
                graph_output[num_tokens:], torch.ones_like(graph_output[num_tokens:])
            )
    assert [rows.shape[0] for rows in layer.rows_seen] == [10, 7, 13, bucket]


@pytest.mark.cpu_only
def test_glm5_next_bf16_and_partial_loading(monkeypatch) -> None:
    """Unquantized BF16 strict/partial load_weights, split fusions, and in-place post-load caches."""
    from tensorrt_llm._torch.models.checkpoints import model_hooks
    from tensorrt_llm._torch.models.checkpoints.hf.glm5_next_weight_mapper import (
        Glm5NextHfWeightMapper,
    )
    from tensorrt_llm._torch.models.modeling_glm5_next import (
        Glm5NextLinearAttention,
        Glm5NextSparseAttention,
    )
    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextVisionModel
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._torch.modules.linear import Linear, WeightMode, WeightsLoadingConfig

    class _FakeKDA(Glm5NextLinearAttention):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.finalized = 0
            self.q_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
            self.q_conv1d = torch.nn.Conv1d(4, 4, 2, groups=4, bias=False, dtype=torch.bfloat16)
            self.k_conv1d = torch.nn.Conv1d(4, 4, 2, groups=4, bias=False, dtype=torch.bfloat16)
            self.v_conv1d = torch.nn.Conv1d(4, 4, 2, groups=4, bias=False, dtype=torch.bfloat16)
            self.A_log = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
            self.dt_bias = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.o_norm = SimpleNamespace(
                weight=torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
            )
            self._qkvg_proj_weight = torch.zeros(12, 4, dtype=torch.bfloat16)
            self._w_q_t = torch.zeros(2, 4, dtype=torch.bfloat16)
            self._w_k_t = torch.zeros(2, 4, dtype=torch.bfloat16)
            self._w_v_t = torch.zeros(2, 4, dtype=torch.bfloat16)
            self._A_log_f32 = torch.zeros(2, dtype=torch.float32)
            self._dt_bias_f32 = torch.zeros(4, dtype=torch.float32)
            self._onorm_w_f32 = torch.zeros(4, dtype=torch.float32)
            self._packed_conv_weight = torch.zeros(12, 2, dtype=torch.bfloat16)
            self._mtp_conv_weights = tuple(torch.zeros(4, 2, dtype=torch.float32) for _ in range(3))

        def shard_checkpoint_tensor(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        def finalize_weights(self) -> None:
            self.finalized += 1

    class _CpuLinear(Linear):
        def __init__(
            self,
            out_features: int,
            in_features: int,
            weight_mode: WeightMode = WeightMode.VANILLA,
        ) -> None:
            torch.nn.Module.__init__(self)
            self.quant_config = None
            self.weights_loading_config = WeightsLoadingConfig(weight_mode=weight_mode)
            self.weight = torch.nn.Parameter(
                torch.zeros(out_features, in_features, dtype=torch.bfloat16)
            )
            self.calls: list[tuple[list[dict[str, torch.Tensor]], bool]] = []

        def load_weights(
            self,
            weights: list[dict[str, torch.Tensor]],
            allow_partial_loading: bool = False,
        ) -> None:
            self.calls.append((weights, allow_partial_loading))
            if self.weights_loading_config.weight_mode == WeightMode.FUSED_GATE_UP_LINEAR:
                half = self.weight.shape[0] // 2
                for idx, part in enumerate(weights):
                    if "weight" in part:
                        self.weight.data[idx * half : (idx + 1) * half].copy_(part["weight"])
            elif weights and "weight" in weights[0]:
                self.weight.data.copy_(weights[0]["weight"])

    class _FakeFusedHolder(torch.nn.Module):
        FUSED_LINEARS = (("fused_ab", ("a_proj", "b_proj")),)

        def __init__(self) -> None:
            super().__init__()
            self.fused_ab = _CpuLinear(4, 4)

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
            self.untouched = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
            self.self_attn = _FakeKDA()
            self.fused = _FakeFusedHolder()
            self.dense_mlp = GatedMLP.__new__(GatedMLP)
            torch.nn.Module.__init__(self.dense_mlp)
            self.dense_mlp.gate_up_proj = _CpuLinear(4, 4, WeightMode.FUSED_GATE_UP_LINEAR)
            self.mlp = SimpleNamespace(
                experts=SimpleNamespace(
                    initial_local_expert_ids=[0, 1],
                    num_experts=2,
                    quant_config=None,
                    load_weights=Mock(),
                    post_load_weights=Mock(),
                )
            )

    layer0, layer1 = _FakeLayer(), _FakeLayer()
    model = Glm5NextForCausalLM.__new__(Glm5NextForCausalLM)
    torch.nn.Module.__init__(model)
    model.quantized = False
    model.draft_model = None
    model.spec_worker = None
    model.spec_config = None
    model.schedule = SimpleNamespace(num_layers=2)
    model.mtp_layers = []
    model.model = SimpleNamespace(
        layers=[layer0, layer1],
        embed_tokens=torch.nn.Module(),
        norm=torch.nn.Module(),
    )
    model.lm_head = torch.nn.Module()
    monkeypatch.setattr(model, "_load_device", lambda: torch.device("cpu"))

    mapper = Glm5NextHfWeightMapper()

    def _reload(
        dest_to_key: dict[str, str],
        weights: dict[str, torch.Tensor],
        *,
        partial: bool = True,
    ) -> None:
        monkeypatch.setattr(
            mapper,
            "audit",
            lambda keys: SimpleNamespace(destinations=dest_to_key, unresolved=set()),
        )
        model_hooks.call_load_weights(
            model.load_weights, weights, mapper, allow_partial_loading=partial
        )

    # 1. Strict unquantized BF16 load (allow_partial_loading=False) runs completeness checks.
    strict_model = Glm5NextForCausalLM.__new__(Glm5NextForCausalLM)
    torch.nn.Module.__init__(strict_model)
    strict_model.quantized = False
    strict_model.schedule = SimpleNamespace(num_layers=1)
    strict_model.mtp_layers = []
    strict_layer = torch.nn.Module()
    strict_layer.norm = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    strict_model.model = SimpleNamespace(
        layers=[strict_layer],
        embed_tokens=torch.nn.Module(),
        norm=torch.nn.Module(),
    )
    strict_model.lm_head = torch.nn.Module()
    monkeypatch.setattr(strict_model, "_load_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        mapper,
        "audit",
        lambda keys: SimpleNamespace(
            destinations={"model.layers.0.norm": "model.language_model.layers.0.norm"},
            unresolved=set(),
        ),
    )
    strict_model.load_weights(
        {"model.language_model.layers.0.norm": torch.full((4,), 7.0, dtype=torch.bfloat16)},
        weight_mapper=mapper,
    )
    assert torch.equal(strict_layer.norm.data, torch.full((4,), 7.0, dtype=torch.bfloat16))
    monkeypatch.setattr(
        mapper, "audit", lambda keys: SimpleNamespace(destinations={}, unresolved=set())
    )
    with pytest.raises(ValueError, match="no checkpoint tensor reached"):
        strict_model.load_weights({}, weight_mapper=mapper)

    # 2. Partial norm + expert reload skips absent owners and defers post-load hooks.
    _reload(
        {"model.layers.0.norm": "model.language_model.layers.0.norm"},
        {"model.language_model.layers.0.norm": torch.full((4,), 3.0, dtype=torch.bfloat16)},
    )
    assert torch.equal(layer0.norm.data, torch.full((4,), 3.0, dtype=torch.bfloat16))
    assert torch.equal(layer0.untouched.data, torch.ones(4, dtype=torch.bfloat16))
    assert torch.equal(layer1.norm.data, torch.zeros(4, dtype=torch.bfloat16))
    layer0.mlp.experts.load_weights.assert_not_called()

    expert_tensor = torch.ones((2, 2), dtype=torch.bfloat16)
    _reload(
        {
            "model.layers.0.mlp.experts.0.gate_proj.weight": (
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
            )
        },
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight": expert_tensor},
    )
    layer0.mlp.experts.load_weights.assert_called_once_with(
        [{"0.w1.weight": expert_tensor}], allow_partial_loading=True
    )
    layer0.mlp.experts.post_load_weights.assert_not_called()

    # 3. KDA post_load_weights refreshes derived constants in place (preserving data_ptr for CUDA graphs).
    kda = layer0.self_attn
    ptrs_before = (
        kda._qkvg_proj_weight.data_ptr(),
        kda._w_q_t.data_ptr(),
        kda._dt_bias_f32.data_ptr(),
        kda._packed_conv_weight.data_ptr(),
        kda._mtp_conv_weights[0].data_ptr(),
    )
    q_conv_new = torch.arange(1, 9, dtype=torch.bfloat16).reshape(4, 1, 2)
    _reload(
        {
            "model.layers.0.self_attn.dt_bias": "model.language_model.layers.0.self_attn.dt_bias",
            "model.layers.0.self_attn.q_conv1d.weight": (
                "model.language_model.layers.0.self_attn.q_conv1d.weight"
            ),
        },
        {
            "model.language_model.layers.0.self_attn.dt_bias": torch.full((4,), 2.5),
            "model.language_model.layers.0.self_attn.q_conv1d.weight": q_conv_new,
        },
    )
    assert kda.finalized == 0
    kda.post_load_weights()
    assert (
        kda._qkvg_proj_weight.data_ptr(),
        kda._w_q_t.data_ptr(),
        kda._dt_bias_f32.data_ptr(),
        kda._packed_conv_weight.data_ptr(),
        kda._mtp_conv_weights[0].data_ptr(),
    ) == ptrs_before
    assert torch.equal(kda._dt_bias_f32, torch.full((4,), 2.5))
    assert torch.equal(kda._w_q_t, q_conv_new.squeeze(1).transpose(0, 1))
    assert torch.equal(kda._packed_conv_weight[:4], q_conv_new.squeeze(1))
    assert torch.equal(kda._mtp_conv_weights[0], q_conv_new.squeeze(1).float())

    # 4. Sparse attention post_load_weights refreshes absorbed_kv_b in place after .data.copy_,
    #    including when absorbed_kv_b() was first materialized under torch.inference_mode().
    sparse = Glm5NextSparseAttention.__new__(Glm5NextSparseAttention)
    torch.nn.Module.__init__(sparse)
    sparse.num_heads, sparse.qk_nope_head_dim, sparse.v_head_dim, sparse.kv_lora_rank = 2, 2, 2, 4
    sparse.kv_b_proj = SimpleNamespace(
        weight=torch.nn.Parameter(torch.ones(8, 4, dtype=torch.bfloat16))
    )
    with torch.inference_mode():
        w_k0, w_v_t0 = sparse.absorbed_kv_b()
    assert not w_k0.is_inference() and not w_v_t0.is_inference()
    wk_ptr, wv_ptr = w_k0.data_ptr(), w_v_t0.data_ptr()
    sparse.kv_b_proj.weight.data.copy_(torch.full((8, 4), 4.0, dtype=torch.bfloat16))
    sparse.post_load_weights()
    w_k1, w_v_t1 = sparse.absorbed_kv_b()
    assert (w_k1.data_ptr(), w_v_t1.data_ptr()) == (wk_ptr, wv_ptr)
    assert torch.equal(w_k1, torch.full((2, 2, 4), 4.0, dtype=torch.bfloat16))
    assert torch.equal(w_v_t1, torch.full((2, 4, 2), 4.0, dtype=torch.bfloat16))
    # Fallback rebuilds if a pre-existing cached tensor is an inference tensor.
    with torch.inference_mode():
        sparse._absorbed_kv_b_cache = (
            (sparse.kv_b_proj.weight.data_ptr(), sparse.kv_b_proj.weight._version),
            w_k1.clone(),
            w_v_t1.clone(),
        )
    sparse.post_load_weights()
    w_k2, w_v_t2 = sparse.absorbed_kv_b()
    assert not w_k2.is_inference() and not w_v_t2.is_inference()

    # 5. Split fused projections: gate_up_proj loads per-shard; replicated fusions stage across buckets.
    gate_w = torch.full((2, 4), 5.0, dtype=torch.bfloat16)
    up_w = torch.full((2, 4), 6.0, dtype=torch.bfloat16)
    _reload(
        {"model.layers.0.dense_mlp.gate_proj.weight": "k_gate"},
        {"k_gate": gate_w},
    )
    _reload(
        {"model.layers.0.dense_mlp.up_proj.weight": "k_up"},
        {"k_up": up_w},
    )
    assert torch.equal(layer0.dense_mlp.gate_up_proj.weight.data, torch.cat([gate_w, up_w], dim=0))

    # NVFP4 gate_up_proj stages coupled (weight, weight_scale) across halves without requiring
    # input_scale (omitted input_scale keeps static input_scale/alpha unless
    # force_dynamic_quantization=True, which post_load_weights() rejects for static NVFP4), then
    # allows a later scalar-only weight_scale_2 bucket.
    from tensorrt_llm._torch.modules.linear import NVFP4LinearMethod
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    nvfp4_proj = layer0.dense_mlp.gate_up_proj
    nvfp4_proj.quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    nvfp4_proj.calls.clear()
    model.pre_reload_weights()
    _reload(
        {
            "model.layers.0.dense_mlp.gate_proj.weight": "ngw",
            "model.layers.0.dense_mlp.gate_proj.weight_scale": "ngs",
        },
        {"ngw": gate_w, "ngs": torch.ones((2, 1), dtype=torch.uint8)},
    )
    assert len(nvfp4_proj.calls) == 0
    _reload(
        {
            "model.layers.0.dense_mlp.up_proj.weight": "nuw",
            "model.layers.0.dense_mlp.up_proj.weight_scale": "nus",
        },
        {"nuw": up_w, "nus": torch.ones((2, 1), dtype=torch.uint8)},
    )
    assert len(nvfp4_proj.calls) == 1
    _reload(
        {
            "model.layers.0.dense_mlp.gate_proj.weight_scale_2": "ngs2",
            "model.layers.0.dense_mlp.up_proj.weight_scale_2": "nus2",
        },
        {"ngs2": torch.tensor(1.0), "nus2": torch.tensor(2.0)},
    )
    assert len(nvfp4_proj.calls) == 2
    assert nvfp4_proj.calls[1][1] is True
    assert torch.equal(nvfp4_proj.calls[1][0][0]["weight_scale_2"], torch.tensor(1.0))
    assert torch.equal(nvfp4_proj.calls[1][0][1]["weight_scale_2"], torch.tensor(2.0))
    model.post_load_weights()
    nvfp4_proj.quant_config = None

    # Static NVFP4 projection with weight_scale_2 and no input_scale fails post_load_weights();
    # pre_reload_weights() clears stale NVFP4 temporary scale lists after a failed update.
    nvfp4_static = torch.nn.Module()
    nvfp4_static.quant_method = NVFP4LinearMethod()
    nvfp4_static.input_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    nvfp4_static.force_dynamic_quantization = False
    nvfp4_static.tmp_nvfp4_weight_scales = {"gate": torch.ones(1)}
    nvfp4_static.tmp_nvfp4_weight_scale_2_list = [torch.tensor(1.0)]
    model.nvfp4_static = nvfp4_static
    with pytest.raises(ValueError, match="without input_scale"):
        model.post_load_weights()
    nvfp4_static.tmp_nvfp4_input_scales_list = [torch.tensor(1.0)]
    model.post_load_weights()
    del nvfp4_static.tmp_nvfp4_input_scales_list
    nvfp4_static.force_dynamic_quantization = True
    model.post_load_weights()
    # Reverse mismatch: input_scale without weight_scale_2 fails even when dynamic quant is on.
    del nvfp4_static.tmp_nvfp4_weight_scale_2_list
    nvfp4_static.tmp_nvfp4_input_scales_list = [torch.tensor(1.0)]
    with pytest.raises(ValueError, match="without weight_scale_2"):
        model.post_load_weights()
    model.pre_reload_weights()
    assert not hasattr(nvfp4_static, "tmp_nvfp4_weight_scales")
    assert not hasattr(nvfp4_static, "tmp_nvfp4_input_scales_list")
    assert not hasattr(nvfp4_static, "tmp_nvfp4_weight_scale_2_list")
    delattr(model, "nvfp4_static")

    model.pre_reload_weights()
    part_a = torch.full((2, 4), 8.0, dtype=torch.bfloat16)
    part_b = torch.full((2, 4), 9.0, dtype=torch.bfloat16)
    _reload({"model.layers.0.fused.a_proj.weight": "k_a"}, {"k_a": part_a})
    _reload({"model.layers.0.fused.b_proj.weight": "k_b"}, {"k_b": part_b})
    assert torch.equal(layer0.fused.fused_ab.weight.data, torch.cat([part_a, part_b], dim=0))
    # Two-bucket FP8 weight_scale_inv staging concatenates scales in source order.
    scale_a = torch.full((1, 1), 1.25, dtype=torch.float32)
    scale_b = torch.full((1, 1), 2.5, dtype=torch.float32)
    layer0.fused.fused_ab.calls.clear()
    _reload({"model.layers.0.fused.a_proj.weight_scale_inv": "ks_a"}, {"ks_a": scale_a})
    assert layer0.fused.fused_ab.calls == []
    _reload({"model.layers.0.fused.b_proj.weight_scale_inv": "ks_b"}, {"ks_b": scale_b})
    assert len(layer0.fused.fused_ab.calls) == 1
    assert torch.equal(
        layer0.fused.fused_ab.calls[0][0][0]["weight_scale_inv"],
        torch.cat([scale_a, scale_b], dim=0),
    )
    model.post_load_weights()
    # Incomplete staged group raises at post_load_weights() and stays pending until pre_reload_weights().
    _reload({"model.layers.0.fused.a_proj.weight": "k_a"}, {"k_a": part_a})
    with pytest.raises(ValueError, match="incomplete fused projections"):
        model.post_load_weights()
    with pytest.raises(ValueError, match="incomplete fused projections"):
        model.post_load_weights()
    model.pre_reload_weights()
    model.post_load_weights()

    # 6. Glm5NextVLM forwarding + vision downsample GEMM cache refreshes in place.
    vlm = Glm5NextVLM.__new__(Glm5NextVLM)
    torch.nn.Module.__init__(vlm)
    vlm.mm_encoder = SimpleNamespace(load_weights=Mock())
    vlm.llm = SimpleNamespace(load_weights=Mock())

    text_weights = {"model.language_model.layers.0.norm": torch.zeros(4)}
    model_hooks.call_load_weights(vlm.load_weights, text_weights, None, allow_partial_loading=True)
    vlm.mm_encoder.load_weights.assert_not_called()
    vlm.llm.load_weights.assert_called_once_with(text_weights, allow_partial_loading=True)

    vlm.llm.load_weights.reset_mock()
    visual_weights = {"model.visual.blocks.0.norm1.weight": torch.zeros(4)}
    model_hooks.call_load_weights(
        vlm.load_weights, visual_weights, None, allow_partial_loading=True
    )
    vlm.mm_encoder.load_weights.assert_called_once_with(visual_weights, allow_partial_loading=True)
    vlm.llm.load_weights.assert_called_once_with(visual_weights, allow_partial_loading=True)

    vit = Glm5NextVisionModel.__new__(Glm5NextVisionModel)
    torch.nn.Module.__init__(vit)
    vit.spatial_merge_size = 2
    vit.post_layernorm = torch.nn.Identity()
    vit.merger = torch.nn.Identity()
    vit._downsample_gemm_weight = None
    vit.downsample = torch.nn.Conv2d(2, 4, kernel_size=2, stride=2, dtype=torch.bfloat16)
    vit.downsample.weight.data.fill_(1.0)
    vit.downsample.bias.data.zero_()
    # Materializing _downsample_gemm_weight via project_merged() under inference_mode() yields a
    # non-inference buffer that post_load_weights() refreshes in place.
    with torch.inference_mode():
        vit.project_merged(torch.ones(4, 2, dtype=torch.bfloat16))
    assert vit._downsample_gemm_weight is not None
    assert not vit._downsample_gemm_weight.is_inference()
    ds_ptr = vit._downsample_gemm_weight.data_ptr()
    vit.downsample.weight.data.fill_(3.0)
    vit.post_load_weights()
    assert vit._downsample_gemm_weight.data_ptr() == ds_ptr
    assert torch.equal(vit._downsample_gemm_weight, torch.full((4, 8), 3.0, dtype=torch.bfloat16))
    # Fallback also recovers if an inference tensor was somehow cached directly.
    with torch.inference_mode():
        vit._downsample_gemm_weight = (
            vit.downsample.weight.permute(0, 2, 3, 1).reshape(4, -1).contiguous()
        )
    vit.downsample.weight.data.fill_(2.0)
    vit.post_load_weights()
    assert not vit._downsample_gemm_weight.is_inference()
    assert torch.equal(vit._downsample_gemm_weight, torch.full((4, 8), 2.0, dtype=torch.bfloat16))


@pytest.mark.cpu_only
def test_glm5_next_vision_rope_cache_is_per_tile_byte_bounded_and_cleared():
    from collections import OrderedDict

    from tensorrt_llm._torch.models.modeling_glm5_next_vision import Glm5NextVisionModel

    vit = Glm5NextVisionModel.__new__(Glm5NextVisionModel)
    torch.nn.Module.__init__(vit)
    vit.spatial_merge_size = 2
    vit.head_dim = 64
    freq_dim = vit.head_dim // 2
    vit._rope_inv_freq_cpu = 1.0 / (
        10000.0 ** (torch.arange(0, freq_dim, 2, dtype=torch.float32) / freq_dim)
    )
    vit._rope_inv_freq_by_device = {}
    vit._rope_cache = OrderedDict()
    vit._rope_cache_max_tiles = 64
    vit._rope_cache_bytes = 0
    vit._blocks_graph_runner = None
    vit.patch_embed = torch.nn.Module()
    vit.patch_embed.proj = torch.nn.Linear(1, 1, bias=False)

    # Multi-image batches cache individual tiles rather than the whole batch tuple.
    tile_bytes = (1 * 8 * 8) * vit.head_dim * 4 * 2
    vit._rope_cache_max_bytes = tile_bytes + (1 * 8 * 6) * vit.head_dim * 4 * 2
    cos_a, sin_a = vit.rot_pos_emb([[1, 8, 8], [1, 4, 4]])
    assert set(vit._rope_cache.keys()) == {(1, 8, 8, None), (1, 4, 4, None)}
    cos_single, sin_single = vit.rot_pos_emb([[1, 8, 8]])
    assert cos_single is vit._rope_cache[(1, 8, 8, None)][0]
    assert torch.equal(cos_a[:64], cos_single) and torch.equal(sin_a[:64], sin_single)

    # Adding a third tile that pushes total bytes over the cap evicts the LRU tile ((1, 4, 4)),
    # preserving the refreshed MRU tile ((1, 8, 8)).
    vit.rot_pos_emb([[1, 8, 6]])
    assert vit._rope_cache_bytes <= vit._rope_cache_max_bytes
    assert (1, 8, 8, None) in vit._rope_cache
    assert (1, 8, 6, None) in vit._rope_cache
    assert (1, 4, 4, None) not in vit._rope_cache

    # Oversize tiles bypass caching without evicting existing entries.
    vit.rot_pos_emb([[3, 8, 8]])
    assert (3, 8, 8, None) not in vit._rope_cache
    assert (1, 8, 8, None) in vit._rope_cache

    vit.clear_blocks_cuda_graph()
    assert vit._rope_cache == {}
    assert vit._rope_cache_bytes == 0
    assert vit._rope_inv_freq_by_device == {}
