# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Preprocessing unit tests for modeling_nemotron_h_multimodal.py."""

import functools
import importlib
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_multimodal_utils import fuse_input_embeds
from tensorrt_llm._torch.models.modeling_nemotron_h_multimodal import (
    AUDIO_PLACEHOLDER,
    DynamicResolutionImageTiler,
    DynamicResolutionParams,
    NemotronHMultimodalEncoder,
    NemotronHMultimodalInputProcessor,
    NemotronHMultimodalModel,
    NemotronHVisionEncoder,
    _compute_aspect_preserving_size,
    _normalize_vision_weights,
    get_video_target_size_and_feature_size,
    video_to_pixel_values,
)
from tensorrt_llm.inputs import create_input_processor, create_input_processor_with_hash
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.inputs.multimodal_data import AudioData, VideoData

pytestmark = pytest.mark.cpu_only


def test_nemotron_vision_gpu_normalize_remains_opted_out():
    assert NemotronHMultimodalModel.supports_vision_gpu_normalize is False


def make_tiler(**overrides):
    """Create a DynamicResolutionImageTiler with sensible defaults."""
    defaults = {
        "max_model_len": 131072,
        "patch_size": 16,
        "min_num_patches": 4,
        "max_num_patches": 256,
        "downsample_ratio": 0.5,
        "norm_mean": (0.123, 0.456, 0.789),
        "norm_std": (0.321, 0.654, 0.987),
    }
    defaults.update(overrides)
    return DynamicResolutionImageTiler(**defaults)


def test_tiler_rejects_downsample_ratio_ge_1():
    with pytest.raises(ValueError, match="must be < 1"):
        make_tiler(downsample_ratio=1.0)


def test_tiler_rejects_non_half_reduction():
    with pytest.raises(ValueError, match="Only a reduction factor of 2.0"):
        make_tiler(downsample_ratio=0.25)


def test_tiler_accepts_valid_params():
    tiler = make_tiler(downsample_ratio=0.5)
    assert tiler._reduction_factor == 2


@pytest.mark.parametrize(
    "img_size, budget, min_patches, expected_ps, expected_emb",
    # The `expected_ps` can be calculated via:
    # 1. `closest_patch_h = round(h / patch_size + 0.5)`. Similar formula for w.
    # 2. `factor = min(sqrt(budget / (closest_patch_h * closest_patch_w)), 1.0)`.
    # 3. `target_h = floor(factor * closest_patch_h)`. Similar formula for w.
    # 4. If `target_h * target_w < min_patches < budget`: scale each dim up by
    #    `sqrt(min_patches / (target_h * target_w))` + ceil.
    # 5. Round to even.
    # Then `expected_emb` can be derived from those 2 target values + budget.
    [
        pytest.param(
            (320, 320),
            1000,
            4,
            (20, 20),
            100,
            id="square_generous",
        ),
        pytest.param(
            (320, 320),
            16,
            4,
            (4, 4),
            4,
            id="tight_budget",
        ),
        pytest.param(
            (200, 200),
            169,
            4,
            (14, 12),
            42,
            id="odd_targets_rounding",
        ),
        # This tests `min_patches=16` is enforced.
        pytest.param(
            (32, 32),
            100,
            16,
            (4, 4),
            4,
            id="min_num_patches_enforced",
        ),
        pytest.param(
            (480, 160),
            100,
            4,
            (18, 4),
            18,
            id="landscape",
        ),
    ],
)
def test_process_media(img_size, budget, min_patches, expected_ps, expected_emb):
    tiler = make_tiler(patch_size=16, min_num_patches=min_patches)
    img = Image.new("RGB", img_size)
    params, token_count = tiler.process_media(img, budget)

    assert params.patch_size == expected_ps
    assert params.num_embeddings == expected_emb
    assert params.num_tiles == 1
    assert params.media is img
    assert token_count == params.patch_size[0] * params.patch_size[1]
    # Pixel shuffle requires even patch dimensions (groups 2x2 patches into 1 token) given the
    # default downsample ratio.
    assert params.patch_size[0] % 2 == 0
    assert params.patch_size[1] % 2 == 0


@pytest.mark.parametrize("num_images", [1, 2, 3, 5])
def test_compute_params_multiple_images(num_images):
    rng = random.Random(42)
    tiler = make_tiler(patch_size=16)
    imgs = [Image.new("RGB", (rng.randint(32, 64), rng.randint(32, 64))) for _ in range(num_images)]
    result = tiler.compute_params(imgs, num_tokens_available=1000)
    assert len(result) == num_images
    # Pixel shuffle requires even patch dimensions (groups 2x2 patches into 1 token) given the
    # default downsample ratio.
    for params in result:
        assert params.patch_size[0] % 2 == 0
        assert params.patch_size[1] % 2 == 0


def test_compute_params_over_budget_scales_down():
    tiler = make_tiler(patch_size=16)
    imgs = [Image.new("RGB", (256, 256)), Image.new("RGB", (256, 256))]
    result = tiler.compute_params(imgs, num_tokens_available=50)
    total_emb = sum(p.num_embeddings for p in result)
    # After pixel-shuffle, the budget is scaled up by 4, so total token_count <= 50*4
    # but num_embeddings = token_count / 4, so num_embeddings <= 50.
    assert total_emb <= 50


def test_compute_params_raises_on_unconvergeable():
    tiler = make_tiler(patch_size=16)
    imgs = [Image.new("RGB", (64, 64))]
    # Patch process_media to always return a huge token count so it never converges.
    with mock.patch.object(
        tiler,
        "process_media",
        return_value=(
            DynamicResolutionParams(
                media=imgs[0],
                num_tiles=1,
                num_embeddings=999999,
                patch_size=(100, 100),
            ),
            999999,
        ),
    ):
        with pytest.raises(ValueError, match="failed to converge"):
            tiler.compute_params(imgs, num_tokens_available=10)


def _make_processor(**overrides):
    """Create a NemotronHMultimodalInputProcessor with mocked heavy dependencies."""
    return _make_nano_processor(sound_config=None, **overrides)


def test_video_pruning_rate_changes_the_cache_fingerprint():
    proc = _make_processor()
    proc.video_pruning_rate = 0.0
    without_evs = proc.get_cache_fingerprint()
    proc.video_pruning_rate = 0.5
    assert proc.get_cache_fingerprint() != without_evs


def _make_nano_processor(*, sound_config, **overrides):
    """Shared factory for NemotronHMultimodalInputProcessor with mocked heavy deps.

    Args:
        sound_config: Value for config.sound_config (None disables audio).
        **overrides: Forwarded to config fields and hf_processor attributes.
    """
    hf_processor = mock.Mock()
    hf_processor.max_num_tiles = overrides.get("max_num_tiles", 6)
    hf_processor.use_thumbnail = overrides.get("use_thumbnail", True)

    tokenizer = mock.Mock()
    tokenizer.encode = mock.Mock(
        side_effect=lambda text, **kw: (
            torch.tensor(list(range(len(text)))).unsqueeze(0)
            if kw.get("return_tensors") == "pt"
            else list(range(len(text)))
        )
    )

    config = mock.Mock()
    config.torch_dtype = torch.bfloat16
    config.force_image_size = overrides.get("image_size", 512)
    config.patch_size = overrides.get("patch_size", 16)
    config.downsample_ratio = overrides.get("downsample_ratio", 0.5)
    config.img_context_token_id = 20
    config.video_context_token_id = overrides.get("video_context_token_id", 21)
    config.img_context_token = "<image>"
    config.video_context_token = "<video>"
    config.img_start_token = "<img>"
    config.img_end_token = "</img>"
    config.ps_version = "v2"
    config.max_sequence_length = overrides.get("max_model_len", 131072)
    config.norm_mean = overrides.get("norm_mean", (0.48145466, 0.4578275, 0.40821073))
    config.norm_std = overrides.get("norm_std", (0.26862954, 0.26130258, 0.27577711))
    config.vision_config.args = {
        "min_num_patches": overrides.get("min_num_patches", 1024),
        "max_num_patches": overrides.get("max_num_patches", 13312),
    }
    config.sound_config = sound_config
    config.sound_context_token = AUDIO_PLACEHOLDER

    # Video temporal compression config - must be explicit so `Mock` doesn't auto-create truthy
    # attributes that trigger the mutual-exclusion guard.
    config.vision_config.video_temporal_patch_size = overrides.get("video_temporal_patch_size", 1)
    config.vision_config.video_target_num_patches = overrides.get("video_target_num_patches", None)
    config.vision_config.video_target_img_size = overrides.get("video_target_img_size", None)
    config.vision_config.video_maintain_aspect_ratio = overrides.get(
        "video_maintain_aspect_ratio", False
    )

    with mock.patch(
        "tensorrt_llm._torch.models.modeling_nemotron_h_multimodal.transformers"
        ".AutoImageProcessor.from_pretrained",
        return_value=hf_processor,
    ):
        proc = NemotronHMultimodalInputProcessor(
            model_path="/fake",
            config=config,
            tokenizer=tokenizer,
        )

    # Use distinct image framing IDs, as the production tokenizer does.
    proc._img_start_token_ids = [500]
    proc._img_end_token_ids = [501]
    proc.image_start_token_id = 500
    proc.image_end_token_id = 501

    # When sound_config is None, the constructor still runs
    # `self._sound_context_token_id = getattr(config, "sound_context_token_id", None)`
    # against the Mock config, which returns a Mock instead of None. That
    # would later sneak into get_mm_token_ids / get_mm_special_token_ids and
    # raise "Mock object cannot be interpreted as an integer" inside
    # torch.tensor. Force the audio attributes to None to match the real
    # no-audio case. (When sound_config is provided, __init__ overwrites
    # these from the tokenizer, so the audio path is unaffected.)
    if sound_config is None:
        proc._sound_context_token_id = None
        proc._sound_start_token_id = None
        proc._sound_end_token_id = None

    return proc


def test_nemotron_media_tokenization_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import UserString

    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    from tensorrt_llm.sampling_params import SamplingParams
    from tensorrt_llm.tokenizer import TransformersTokenizer

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "20")
    config = _make_processor().config

    def make(tokenizer: object, enabled: bool = True) -> NemotronHMultimodalInputProcessor:
        with mock.patch.object(transformers.AutoImageProcessor, "from_pretrained"):
            return NemotronHMultimodalInputProcessor(
                "/fake", config, tokenizer, enable_tokenization_cache=enabled
            )

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(dict(zip(alphabet, range(len(alphabet)))), []))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(" ", "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", len(alphabet))]
    )
    image = "<img><image></img>"
    markers = ["<img>", "</img>", "<SPECIAL_11>"]
    raw = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", additional_special_tokens=markers + ["<image>"]
    )
    original = TransformersTokenizer(raw)
    assert NemotronHMultimodalInputProcessor.supports_tokenization_cache
    plain = make(original, False)
    options = dict(add_special_tokens=False, return_tensors="pt")
    prompt = f"history<SPECIAL_11>{image}"
    with mock.patch("tensorrt_llm.inputs.tokenization.logger.warning") as warn:
        proc = make(original)
        ids = raw.encode("hello", add_special_tokens=False)
        assert isinstance(proc.tokenizer, TransformersTokenizer)
        assert proc.tokenizer.decode_incrementally(ids, stream_interval=1)[0] == raw.decode(ids)
        assert proc.tokenizer is original and original.tokenizer is raw
        assert plain.tokenizer is original and plain._media_encoder is None
        cached = proc._media_encoder
        assert cached is not None
        torch.testing.assert_close(cached.encode(image, **options), raw.encode(image, **options))
        warn.assert_not_called()
        for _ in range(2):
            cached.encode(prompt, add_special_tokens=True, return_tensors="pt")
        warn.assert_called_once()
        assert "Media token cache declined" in warn.call_args.args[0]
    for text in (prompt, f"history<SPECIAL_11>edit{image}"):
        torch.testing.assert_close(cached.encode(text, **options), raw.encode(text, **options))
    assert (cached._cache.requests, cached._cache.hits) == (2, 1)
    inputs = {
        "prompt": "history<SPECIAL_11>" + "text " * 10 + "<image>",
        "multi_modal_data": {"image": [Image.new("RGB", (64, 64))]},
    }
    actual, _ = proc.call_with_text_prompt(inputs, SamplingParams())
    expected, _ = plain.call_with_text_prompt(inputs, SamplingParams())
    assert actual == expected
    assert (cached._cache.requests, cached._cache.hits) == (3, 2)
    assert set(cached._markers) == set(markers)
    with mock.patch.object(cached, "_tokenizer") as fallback:
        assert cached([prompt], **options) is fallback.return_value
        for args in [("<img>",), ("plain text " * 2,), (UserString(prompt),), (prompt, "pair")]:
            assert cached.encode(*args, **options) is fallback.encode.return_value
            fallback.encode.assert_called_with(*args, **options)
        for override in (
            {"add_special_tokens": True},
            {"return_tensors": UserString("pt")},
            {"return_tensors": "np"},
            {"max_length": 4},
        ):
            kwargs = {**options, **override}
            assert cached.encode(prompt, **kwargs) is fallback.encode.return_value
            fallback.encode.assert_called_with(prompt, **kwargs)

    class CustomTokenizer(PreTrainedTokenizerFast):
        pass

    custom = CustomTokenizer(tokenizer_object=raw.backend_tokenizer)
    declined = make(custom)
    assert declined.tokenizer is custom and declined._media_encoder is None
    for post in (
        processors.TemplateProcessing(single="$A $A"),
        processors.BertProcessing(("x", 1), ("y", 2)),
    ):
        raw.backend_tokenizer.post_processor = post
        declined = make(raw)
        assert declined.tokenizer is raw and declined._media_encoder is None
    raw.backend_tokenizer.post_processor = processors.ByteLevel()
    audio = ["<|im_start|>", "<so_start>", "<so_end>"]
    raw.add_special_tokens({"additional_special_tokens": audio})
    proc = make(raw)
    assert proc.tokenizer is raw
    omni = proc._media_encoder
    assert omni is not None
    prompt = "<|im_start|>user<so_start>sound<so_end>"
    torch.testing.assert_close(omni.encode(prompt, **options), raw.encode(prompt, **options))
    assert omni._cache.requests == 1
    assert set(omni._markers) == set(markers + audio)


class TestNemotronHMultimodalInputProcessor:
    """Verify token counts produced by NemotronHMultimodalInputProcessor methods."""

    @pytest.mark.parametrize(
        "img_size, expected_features", [((320, 320), 64), ((160, 160), 25), ((480, 160), 56)]
    )
    def test_expanded_image_with_dynamic_resolution(self, img_size, expected_features):
        proc = _make_processor(max_num_patches=256, min_num_patches=4)
        image = Image.new("RGB", img_size)
        data, expanded = proc._process_images_dynamic([image], proc.img_context_token)
        assert data["num_tokens_per_image"] == [expected_features]
        assert (
            expanded
            == proc.img_start_token
            + proc.img_context_token * expected_features
            + proc.img_end_token
        )

    @pytest.mark.parametrize("num_images", [1, 2, 3])
    def test_process_images_dynamic_token_count(self, num_images):
        """Total image tokens in input_ids should match sum of per-image num_embeddings."""
        proc = _make_processor(max_num_patches=256, min_num_patches=4)
        imgs = [Image.new("RGB", (321, 456)) for _ in range(num_images)]
        prompt = "Hello " + " world ".join(proc.img_context_token for _ in imgs) + " end"

        processed_data, input_ids = proc._process_images_dynamic(imgs, prompt)

        assert len(processed_data["num_tokens_per_image"]) == num_images
        for num_tok in processed_data["num_tokens_per_image"]:
            assert num_tok > 0
        assert processed_data["image_sizes"] is not None
        assert len(processed_data["image_sizes"]) == num_images
        # Each image_size entry should be (H_pixels, W_pixels) matching resize.
        for size, num_tok in zip(
            processed_data["image_sizes"], processed_data["num_tokens_per_image"]
        ):
            h_pixels, w_pixels = size
            h_patches = h_pixels // proc.patch_size
            w_patches = w_pixels // proc.patch_size
            assert num_tok == (h_patches * w_patches) // 4

    def test_process_images_dynamic_budget_respects_text_length(self):
        """Longer text prompts should leave fewer tokens for images."""
        processor = _make_processor(max_model_len=1000, max_num_patches=512, min_num_patches=4)
        img = Image.new("RGB", (512, 512))
        # NOTE: in the below budget calculations, the 4 comes from the `reduction_factor ** 2`
        # multiplication.
        # Budget: (1000 - 2 - 4) * 4 = 3976
        short_prompt = "A" + processor.img_context_token + "B"
        # Budget: (1000 - 901 - 4) * 4 = 380
        long_prompt = "A" * 900 + processor.img_context_token + "B"

        data_short, _ = processor._process_images_dynamic([img], short_prompt)
        data_long, _ = processor._process_images_dynamic([img], long_prompt)

        assert data_short["num_tokens_per_image"][0] > data_long["num_tokens_per_image"][0]
        tokenized, _ = processor._process_images_dynamic(
            [img], processor.img_context_token, [1] * 900 + [processor.img_context_token_id, 2]
        )
        assert tokenized["image_sizes"] == data_long["image_sizes"]
        # The item key holds the size of the same plan, computed from the request's
        # inputs before the processor runs. The text is tokenized once for both.
        tokenizations = processor.tokenizer.encode.call_count
        (entry,) = processor.get_mm_item_hash_inputs("image", [img], {"prompt": long_prompt})
        assert entry == {"image_sizes": data_long["image_sizes"][0]}
        assert processor.tokenizer.encode.call_count == tokenizations
        (entry,) = processor.get_mm_item_hash_inputs("image", [img], {"prompt": short_prompt})
        assert entry == {"image_sizes": data_short["image_sizes"][0]}
        assert processor.tokenizer.encode.call_count == tokenizations
        memo = processor._text_length_memo
        assert all(type(digest) is bytes and len(digest) == 32 for digest, _ in memo)
        assert {length: count for (_, length), count in memo.items()} == {2: 2, 901: 901}
        token_ids = [1] * 900 + [processor.img_context_token_id, 2]
        (entry,) = processor.get_mm_item_hash_inputs(
            "image", [img], {"prompt_token_ids": token_ids}
        )
        assert entry == {"image_sizes": tokenized["image_sizes"][0]}

    def test_concurrent_image_plans_tokenize_each_prompt_once(self) -> None:
        processor = _make_processor()
        processor.tokenizer.encode.reset_mock()
        images = [Image.new("RGB", (32, 32))]
        texts = [f"Prompt {i}" for i in range(64)]
        barrier = Barrier(8, timeout=10)

        def process(text: str) -> None:
            prompt = text + processor.img_context_token
            processor.get_mm_item_hash_inputs("image", images, {"prompt": prompt})
            # Let all workers plan their items before any worker processes its image.
            barrier.wait()
            processor._process_images_dynamic(images, prompt)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(process, texts))
        calls = processor.tokenizer.encode.call_args_list
        assert sorted(call.args[0] for call in calls) == sorted(texts)

    def test_process_images_dynamic_mismatched_placeholders_raises(self):
        """Mismatch between <image> placeholders and image count should raise."""
        proc = _make_processor(max_num_patches=256, min_num_patches=4)
        imgs = [Image.new("RGB", (123, 456)), Image.new("RGB", (321, 654))]
        prompt = "Only one placeholder " + proc.img_context_token + " here"

        with pytest.raises(ValueError, match="doesn't match"):
            proc._process_images_dynamic(imgs, prompt)


@pytest.fixture
def vision_encoder():
    """Create a mock NemotronHVisionEncoder with required attributes."""
    encoder = mock.MagicMock(spec=NemotronHVisionEncoder)
    encoder.llm_hidden_size = 512
    encoder.video_pruning_rate = 0.0
    encoder.norm_mean = [0.1, 0.2, 0.3]
    return encoder


def _wire_bucket_helpers_to_extract_feature(vision_encoder):
    """Make `_encode_*` buckets call `extract_feature*` once per non-empty bucket.

    `forward` now delegates to per-modality bucket helpers, which `MagicMock(spec=...)`
    auto-mocks alongside the encoder. Stub the buckets so they forward to the real
    `extract_feature*` mocks the tests configure — keeping the original
    "did we route through the dynamic/fixed path?" assertions valid.
    """

    def _dynamic(image_data_list):
        return [vision_encoder.extract_feature_dynamic()] if image_data_list else []

    def _fixed(image_data_list):
        return [vision_encoder.extract_feature()] if image_data_list else []

    def _video(video_data_list):
        return []

    vision_encoder._encode_dynamic_image.side_effect = _dynamic
    vision_encoder._encode_fixed_tile.side_effect = _fixed
    vision_encoder._encode_temporal_video.side_effect = _video


def test_forward_dynamic_path(vision_encoder):
    fake_embeds = torch.randn(1, 10, 512)
    vision_encoder.extract_feature_dynamic = mock.MagicMock(return_value=fake_embeds)
    vision_encoder.extract_feature = mock.MagicMock()
    vision_encoder.apply_evs = mock.MagicMock(return_value=([fake_embeds], []))
    _wire_bucket_helpers_to_extract_feature(vision_encoder)

    mm_data = {
        "modality_type": "image",
        "image": {
            "pixel_values": torch.randn(1, 100, 768),
            "image_sizes": [(32, 32)],
        },
    }
    mm_param = mock.MagicMock()
    mm_param.multimodal_data = mm_data

    NemotronHVisionEncoder.forward(vision_encoder, [mm_param])

    vision_encoder.extract_feature_dynamic.assert_called_once()
    vision_encoder.extract_feature.assert_not_called()


def test_forward_fixed_tile_path(vision_encoder):
    fake_embeds = torch.randn(2, 8, 512)
    vision_encoder.extract_feature = mock.MagicMock(return_value=fake_embeds)
    vision_encoder.extract_feature_dynamic = mock.MagicMock()
    vision_encoder.apply_evs = mock.MagicMock(return_value=([fake_embeds], []))
    _wire_bucket_helpers_to_extract_feature(vision_encoder)

    mm_data = {
        "modality_type": "image",
        "image": {
            "pixel_values": torch.randn(2, 3, 512, 512),
            "num_patches": torch.tensor([2]),
        },
    }
    mm_param = mock.MagicMock()
    mm_param.multimodal_data = mm_data

    NemotronHVisionEncoder.forward(vision_encoder, [mm_param])

    vision_encoder.extract_feature.assert_called_once()
    vision_encoder.extract_feature_dynamic.assert_not_called()


# Audio-related helpers and tests.
def _make_extractor_config(**overrides):
    """Return a mock PretrainedConfig with small, realistic extractor values."""
    defaults = dict(
        num_mel_bins=80,
        sampling_rate=16000,
        subsampling_factor=8,
        subsampling_conv_kernel_size=5,
        subsampling_conv_stride=3,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_audio_processor(*, extractor_overrides=None, **overrides):
    """Create a NemotronHMultimodalInputProcessor with audio support and mocked deps."""
    return _make_nano_processor(
        sound_config=_make_extractor_config(**(extractor_overrides or {})),
        **overrides,
    )


class TestAudioInputProcessor:
    def test_expand_audio_placeholders_single(self):
        proc = _make_audio_processor()
        audio = np.random.randn(16000).astype(np.float32)
        ext = proc._audio_extractor
        n_tokens = ext.audio_token_count(len(audio))

        text = f"Hello {AUDIO_PLACEHOLDER} world"
        result = proc._expand_audio_placeholders(text, [audio], ext)

        expected_inner = AUDIO_PLACEHOLDER * n_tokens
        assert f"<so_start>{expected_inner}<so_end>" in result
        assert result.startswith("Hello ")
        assert result.endswith(" world")

    def test_expand_audio_placeholders_multiple(self):
        proc = _make_audio_processor()
        ext = proc._audio_extractor
        audios = [
            np.random.randn(8000).astype(np.float32),
            np.random.randn(32000).astype(np.float32),
        ]
        text = f"A {AUDIO_PLACEHOLDER} B {AUDIO_PLACEHOLDER} C"
        result = proc._expand_audio_placeholders(text, audios, ext)

        # Both placeholders should be expanded.
        assert result.count("<so_start>") == 2
        assert result.count("<so_end>") == 2

    def test_expand_audio_placeholders_mismatch_raises(self):
        proc = _make_audio_processor()
        ext = proc._audio_extractor
        audios = [np.random.randn(8000).astype(np.float32)]
        text = f"{AUDIO_PLACEHOLDER} {AUDIO_PLACEHOLDER}"
        with pytest.raises(ValueError, match="does not match"):
            proc._expand_audio_placeholders(text, audios, ext)

    def test_resample_audios_passthrough(self):
        audio = np.random.randn(16000).astype(np.float32)
        result = NemotronHMultimodalInputProcessor._resample_audios(
            [(audio, 16000)], target_sr=16000
        )
        np.testing.assert_array_equal(result[0], audio)

    def test_resample_audios_resamples(self):
        pytest.importorskip("librosa")
        audio = np.random.randn(16000).astype(np.float32)
        result = NemotronHMultimodalInputProcessor._resample_audios(
            [(audio, 44100)], target_sr=16000
        )
        # Resampled length should differ from the original.
        assert len(result[0]) < len(audio)

    def test_resample_audios_bare_array_uses_target_sr(self):
        audio = np.random.randn(16000).astype(np.float32)
        result = NemotronHMultimodalInputProcessor._resample_audios([audio], target_sr=16000)
        np.testing.assert_array_equal(result[0], audio)

    # `torch.compile` uses a thread pool to compile.
    @pytest.mark.threadleak(enabled=False)
    def test_process_audio_returns_expected_keys(self):
        proc = _make_audio_processor()
        audio = np.random.randn(16000).astype(np.float32)
        text = f"Listen: {AUDIO_PLACEHOLDER}"
        audio_inputs, expanded_text = proc._process_audio(text, [(audio, 16000)])

        assert isinstance(expanded_text, str)
        assert {
            "input_audio_features",
            "feature_attention_mask",
            "audio_num_clips",
        } <= audio_inputs.keys()

    def test_call_audio_stashes_evs_ids_when_evs_enabled(self):
        proc = _make_audio_processor()
        proc.video_pruning_rate = 0.5
        audio = np.random.randn(16000).astype(np.float32)
        inputs = {
            "prompt": f"Listen: {AUDIO_PLACEHOLDER}",
            "multi_modal_data": {"audio": [(audio, 16000)]},
        }

        input_ids, extra_inputs = proc(inputs, None)

        evs_ids = extra_inputs["multimodal_data"]["audio"]["evs_ids"]
        assert evs_ids.dtype == torch.int32
        assert evs_ids.tolist() == input_ids

    def test_process_audio_raises_without_sound_config(self):
        proc = _make_audio_processor()
        proc._audio_extractor = None
        with pytest.raises(ValueError, match="no audio preprocessing"):
            proc._process_audio("test", [np.zeros(100)])


class TestComputeAspectPreservingSize:
    """Tests for `_compute_aspect_preserving_size`."""

    @pytest.mark.parametrize(
        "orig_w, orig_h, target_num_patches, patch_size, ds, desc",
        [
            pytest.param(640, 640, 256, 16, 0.5, "square", id="square"),
            pytest.param(1280, 720, 256, 16, 0.5, "landscape", id="landscape"),
            pytest.param(720, 1280, 256, 16, 0.5, "portrait", id="portrait"),
            pytest.param(100, 1, 64, 16, 0.5, "extreme_landscape", id="extreme_landscape"),
        ],
    )
    def test_dimensions_valid(self, orig_w, orig_h, target_num_patches, patch_size, ds, desc):
        w, h = _compute_aspect_preserving_size(orig_w, orig_h, target_num_patches, patch_size, ds)
        # Both positive.
        assert w > 0 and h > 0
        reduction_factor = int(round(1 / ds))
        divisor = reduction_factor * patch_size
        # Dimensions must be multiples of patch_size.
        assert w % patch_size == 0, f"{desc}: {w=} not multiple of patch_size."
        assert h % patch_size == 0, f"{desc}: {h=} not multiple of patch_size."
        # Dimensions must be multiples of reduction_factor * patch_size (pixel-shuffle).
        assert w % divisor == 0, f"{desc}: {w=} not multiple of {divisor}."
        assert h % divisor == 0, f"{desc}: {h=} not multiple of {divisor}."

    def test_square_input_gives_square_output(self):
        w, h = _compute_aspect_preserving_size(640, 640, 256, 16, 0.5)
        assert w == h

    def test_landscape_wider_than_tall(self):
        w, h = _compute_aspect_preserving_size(1280, 720, 256, 16, 0.5)
        assert w > h

    def test_portrait_taller_than_wide(self):
        w, h = _compute_aspect_preserving_size(720, 1280, 256, 16, 0.5)
        assert h > w

    def test_aspect_ratio_approximately_preserved(self):
        orig_w, orig_h = 1280, 720
        w, h = _compute_aspect_preserving_size(orig_w, orig_h, 256, 16, 0.5)
        orig_ratio = orig_w / orig_h
        result_ratio = w / h
        # Allow tolerance for grid snapping.
        assert abs(result_ratio - orig_ratio) / orig_ratio < 0.5


class TestGetVideoTargetSizeAndFeatureSize:
    """Tests for `get_video_target_size_and_feature_size`."""

    def test_square_mode(self):
        """maintain_aspect_ratio=False should lead to square output."""
        patch_size = 16
        w, h, feat = get_video_target_size_and_feature_size(
            orig_w=1280,
            orig_h=720,
            target_patches=256,
            maintain_aspect_ratio=False,
            patch_size=patch_size,
            downsample_ratio=0.5,
        )
        assert w == h
        side_patches = w // patch_size
        expected_feat = int(side_patches * 0.5) ** 2
        assert feat == expected_feat

    def test_aspect_preserving_mode(self):
        """maintain_aspect_ratio=True -> delegates to _compute_aspect_preserving_size."""
        patch_size = 16
        w, h, feat = get_video_target_size_and_feature_size(
            orig_w=1280,
            orig_h=720,
            target_patches=256,
            maintain_aspect_ratio=True,
            patch_size=patch_size,
            downsample_ratio=0.5,
        )
        # Feature size matches formula.
        expected_feat = int((h // patch_size) * 0.5) * int((w // patch_size) * 0.5)
        assert feat == expected_feat
        # Landscape should be wider.
        assert w > h

    @pytest.mark.parametrize("maintain", [True, False])
    def test_feature_size_positive(self, maintain):
        _, _, feat = get_video_target_size_and_feature_size(
            orig_w=320,
            orig_h=240,
            target_patches=64,
            maintain_aspect_ratio=maintain,
            patch_size=16,
            downsample_ratio=0.5,
        )
        assert feat > 0


class TestVideoToPixelValues:
    """Tests for `video_to_pixel_values`."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("image_mode", ["RGB", "L"])
    @pytest.mark.parametrize(
        "mean, std",
        [
            ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ((0.123, 0.456, 0.789), (0.321, 0.654, 0.987)),
        ],
        ids=["checkpoint", "custom"],
    )
    def test_float_resize_cannot_be_represented_as_uint8(self, dtype, image_mode, mean, std):
        values = np.arange(256, dtype=np.uint8).reshape(16, 16)
        image = Image.fromarray(values)
        if image_mode == "RGB":
            image = Image.merge(
                "RGB", (image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), image)
            )
        norm_mean = torch.tensor(mean).reshape(3, 1, 1)
        norm_std = torch.tensor(std).reshape(3, 1, 1)
        expected = video_to_pixel_values(
            [image], input_size=20, norm_mean=norm_mean, norm_std=norm_std
        )

        raw = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float()
        resized = torch.nn.functional.interpolate(
            raw.unsqueeze(0), size=(20, 20), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 255)
        quantized = resized.round().to(torch.uint8).float().div_(255.0)
        quantized = quantized.sub_(norm_mean).div_(norm_std)

        # Bicubic interpolation produces fractional pixels before normalization.
        assert torch.any(resized != resized.round())
        assert not torch.equal(expected.to(dtype), quantized.to(dtype))

    @pytest.mark.parametrize(
        "image_func",
        [
            functools.partial(Image.new, "RGB", (64, 48)),
            functools.partial(torch.rand, 3, 64, 48),
        ],
    )
    def test_frames(self, image_func):
        num_frames = 5
        frames = [image_func() for _ in range(num_frames)]
        out = video_to_pixel_values(
            frames,
            input_size=512,
            video_target_num_patches=16,
            patch_size=16,
            downsample_ratio=0.5,
        )
        assert out.ndim == 4
        assert out.shape[0] == num_frames
        # 3 channels.
        assert out.shape[1] == 3
        # Output H, W should be multiples of patch_size.
        assert out.shape[2] % 16 == 0
        assert out.shape[3] % 16 == 0

    def test_normalization_applied(self):
        """With norm_mean / norm_std, output should not be in [0, 1]."""
        frames = [Image.new("RGB", (32, 32), color=(128, 128, 128)) for _ in range(2)]
        norm_mean = torch.tensor([0.5, 0.5, 0.5]).reshape(3, 1, 1)
        norm_std = torch.tensor([0.5, 0.5, 0.5]).reshape(3, 1, 1)
        out = video_to_pixel_values(
            frames,
            input_size=32,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        # 128/255 ≈ 0.502, after normalization: (0.502 - 0.5) / 0.5 ≈ 0.004
        # The key check is that normalization was applied (values near 0, not near 0.5).
        assert out.abs().max() < 0.1

    def test_fallback_resizes_to_input_size(self):
        frames = [Image.new("RGB", (64, 48)) for _ in range(2)]
        out = video_to_pixel_values(frames, input_size=128)
        assert out.shape[2] == 128
        assert out.shape[3] == 128


class TestBuildTubeletSeparators:
    """Tests for `NemotronHMultimodalInputProcessor._build_tubelet_separators`."""

    def test_4_frames_T2(self):
        timestamps = [0.0, 0.5, 1.0, 1.5]
        seps = NemotronHMultimodalInputProcessor._build_tubelet_separators(
            timestamps=timestamps, frames_indices=[0, 1, 2, 3], T=2
        )
        assert len(seps) == 2
        # First separator has no leading newline.
        assert not seps[0].startswith("\n")
        # Second separator has leading newline.
        assert seps[1].startswith("\n")
        # Both mention "and" (joining two frames).
        assert " and " in seps[0]
        assert " and " in seps[1]
        # Check frame numbering.
        assert "Frame 1" in seps[0]
        assert "frame 2" in seps[0]
        assert "Frame 3" in seps[1]
        assert "frame 4" in seps[1]

    def test_5_frames_T2_last_group_has_1(self):
        timestamps = [0.0, 0.5, 1.0, 1.5, 2.0]
        seps = NemotronHMultimodalInputProcessor._build_tubelet_separators(
            timestamps=timestamps, frames_indices=list(range(5)), T=2
        )
        # ceil(5/2) = 3 groups.
        assert len(seps) == 3
        # Last group has single frame, no "and".
        assert " and " not in seps[2]
        assert "Frame 5" in seps[2]

    def test_3_frames_T1(self):
        timestamps = [0.0, 1.0, 2.0]
        seps = NemotronHMultimodalInputProcessor._build_tubelet_separators(
            timestamps=timestamps, frames_indices=[0, 1, 2], T=1
        )
        assert len(seps) == 3
        # T=1 means each separator has a single frame, no "and".
        for sep in seps:
            assert " and " not in sep

    def test_separator_ends_with_colon_space(self):
        timestamps = [0.0, 0.5]
        seps = NemotronHMultimodalInputProcessor._build_tubelet_separators(
            timestamps=timestamps, frames_indices=[0, 1], T=2
        )
        assert len(seps) > 0
        for sep in seps:
            assert sep.rstrip().endswith(":")


def _expanded_video_layout(proc, frames, metadata=None, audio=None, run_counts=None):
    # Ordinary frame separator text must have a distinct token in this mock tokenizer.
    proc.tokenizer.encode.side_effect = lambda *args, **kwargs: [100]
    proc._video_placeholder_token_ids = [proc.video_context_token_id]
    video = VideoData(
        frames=frames,
        metadata=metadata or {"fps": 30.0, "frames_indices": list(range(len(frames)))},
        audio=audio,
    )
    ids, _ = proc._expand_video_placeholders_in_token_ids(
        [proc.video_context_token_id], [], {"video": [video]}
    )
    refs, layout = proc.find_mm_item_positions(
        ids, [("video", 0)], None, item_run_cu_offsets=run_counts
    )
    assert refs == (("video", 0),)
    return layout


class TestExpandedVideoTemporal:
    @pytest.mark.parametrize("temporal_size,num_frames", [(1, 4), (2, 4), (2, 5), (2, 8)])
    def test_tubelet_spans_follow_processed_frame_counts(self, temporal_size, num_frames):
        proc = _make_processor(
            max_num_patches=256,
            min_num_patches=4,
            video_temporal_patch_size=temporal_size,
            video_target_num_patches=256,
            video_maintain_aspect_ratio=True,
        )
        frames = np.zeros((num_frames, 270, 480, 3), dtype=np.uint8)
        frames.setflags(write=False)
        layout = _expanded_video_layout(proc, frames)
        preprocessed = proc._process_videos_frames([frames])
        assert proc._compute_video_shape_descriptor(frames) == preprocessed["video_size"][0]
        features = proc._compute_token_numbers_per_video(preprocessed["video_size"])[0]
        assert len(features) == math.ceil(num_frames / temporal_size)
        assert layout.multimodal_run_lengths == [count + 2 for count in features]
        assert layout.multimodal_embedding_lengths == [sum(features)]


# Arbitrary token IDs used across the merge_evs tests.
_IMG_CTX_ID = 20
_VIDEO_CTX_ID = 21
_SOUND_CTX_ID = 30
_SOUND_START = 200
_SOUND_END = 201
_TEXT_TOKEN = 99  # stand-in for any non-special token
_IMG_START = 50
_IMG_END = 51


def _make_merge_model():
    """Create a minimal mock with the attrs/helpers that `merge_evs_mm_embeds` reads."""
    model = mock.MagicMock(spec=NemotronHMultimodalModel)
    model.img_context_token_id = _IMG_CTX_ID
    model.video_context_token_id = _VIDEO_CTX_ID
    model.sound_context_token_id = _SOUND_CTX_ID
    model._build_evs_adjusted_context_ids = functools.partial(
        NemotronHMultimodalModel._build_evs_adjusted_context_ids, model
    )
    model._refresh_evs_runtime_and_slice_context_ids = functools.partial(
        NemotronHMultimodalModel._refresh_evs_runtime_and_slice_context_ids, model
    )
    return model


def _make_runtime(past_seen_token_num: int, chunk_end_pos: int, prompt_len: int):
    return MultimodalRuntimeData(
        past_seen_token_num=past_seen_token_num,
        chunk_end_pos=chunk_end_pos,
        embed_mask_cumsum=torch.zeros(prompt_len, dtype=torch.int64),
    )


def _make_mm_param(modality: str, evs_ids, runtime=None, input_ids_start_offset=0):
    """Build a MultimodalParams for merge_evs_mm_embeds."""
    return MultimodalParams(
        multimodal_data={
            "modality_type": modality,
            modality: {"evs_ids": evs_ids},
        },
        multimodal_runtime=runtime,
        input_ids_start_offset=input_ids_start_offset,
    )


class TestMergeEvsMMEmbeds:
    """Tests for `NemotronHMultimodalModel.merge_evs_mm_embeds`."""

    def test_single_video_two_tubelets(self):
        """Each video_context_token_id placeholder is replaced with the right count."""
        model = _make_merge_model()
        evs_ids = torch.tensor(
            [
                _TEXT_TOKEN,
                _IMG_START,
                # This first item will be expanded to 5 * image context token ID.
                _VIDEO_CTX_ID,
                _IMG_END,
                _IMG_START,
                # This first item will be expanded to 3 * image context token ID.
                _VIDEO_CTX_ID,
                _IMG_END,
                _TEXT_TOKEN,
            ],
            dtype=torch.long,
        )
        param = _make_mm_param("video", evs_ids)
        num_tokens_in_videos = [torch.tensor([5, 3])]
        input_ids = torch.zeros(30, dtype=torch.long)

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        expected = torch.tensor(
            [_TEXT_TOKEN, _IMG_START]
            + [_IMG_CTX_ID] * 5
            + [_IMG_END, _IMG_START]
            + [_IMG_CTX_ID] * 3
            + [_IMG_END, _TEXT_TOKEN],
            dtype=torch.long,
        )
        assert result.shape == input_ids.shape
        assert (result[: len(expected)] == expected).all()

    def test_mixed_image_video_batch(self):
        """Image entry passes through; video entry gets placeholders replaced."""
        model = _make_merge_model()
        image_evs = torch.tensor([10, 11], dtype=torch.long)
        video_evs = torch.tensor(
            [
                _TEXT_TOKEN,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
            ],
            dtype=torch.long,
        )
        # Video span = text + <start> img_ctx*4 <end> <start> img_ctx*2 <end> = 11
        # tokens, so the image request starts at flattened offset 11.
        params = [
            _make_mm_param("video", video_evs, input_ids_start_offset=0),
            _make_mm_param("image", image_evs, input_ids_start_offset=11),
        ]
        num_tokens_in_videos = [torch.tensor([4, 2]), image_evs]
        input_ids = torch.zeros(20, dtype=torch.long)

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, params, input_ids
        )

        expected = torch.tensor(
            # Video: text + <start> img_ctx*4 <end> <start> img_ctx*2 <end>
            [_TEXT_TOKEN, _IMG_START]
            + [_IMG_CTX_ID] * 4
            + [_IMG_END, _IMG_START]
            + [_IMG_CTX_ID] * 2
            + [_IMG_END]
            # Image: passthrough
            + [10, 11],
            dtype=torch.long,
        )
        assert result.shape == input_ids.shape
        assert (result[: len(expected)] == expected).all()

    def test_mixed_audio_video_batch(self):
        """Audio entry passes through; video entry gets placeholders replaced."""
        model = _make_merge_model()
        video_evs = torch.tensor(
            [
                _TEXT_TOKEN,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
            ],
            dtype=torch.long,
        )
        audio_evs = torch.tensor(
            [_SOUND_START, _SOUND_CTX_ID, _SOUND_CTX_ID, _SOUND_END],
            dtype=torch.long,
        )
        # Video span = text + <start> img_ctx*2 <end> = 5 tokens, so the audio
        # request starts at flattened offset 5.
        params = [
            _make_mm_param("video", video_evs, input_ids_start_offset=0),
            _make_mm_param("audio", audio_evs, input_ids_start_offset=5),
        ]
        num_tokens_in_videos = [torch.tensor([2]), None]
        input_ids = torch.zeros(20, dtype=torch.long)

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, params, input_ids
        )

        expected = torch.tensor(
            [_TEXT_TOKEN, _IMG_START]
            + [_IMG_CTX_ID] * 2
            + [_IMG_END]
            + [_SOUND_START, _SOUND_CTX_ID, _SOUND_CTX_ID, _SOUND_END],
            dtype=torch.long,
        )
        assert result.shape == input_ids.shape
        assert (result[: len(expected)] == expected).all()

    def test_trailing_tokens_preserved(self):
        """Tokens after the last placeholder are not dropped."""
        model = _make_merge_model()
        evs_ids = torch.tensor(
            [_VIDEO_CTX_ID, _TEXT_TOKEN, _TEXT_TOKEN],
            dtype=torch.long,
        )
        param = _make_mm_param("video", evs_ids)
        num_tokens_in_videos = [torch.tensor([1])]
        input_ids = torch.zeros(10, dtype=torch.long)

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        expected = torch.tensor(
            [_IMG_CTX_ID, _TEXT_TOKEN, _TEXT_TOKEN],
            dtype=torch.long,
        )
        assert result.shape == input_ids.shape
        assert (result[: len(expected)] == expected).all()

    def test_chunked_prefill_uses_current_context_slice(self):
        """Chunked prefill should write only the active context window."""
        model = _make_merge_model()
        evs_ids = torch.tensor(
            [
                _TEXT_TOKEN,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                88,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                77,
            ],
            dtype=torch.long,
        )
        full_context = torch.tensor(
            [_TEXT_TOKEN, _IMG_START]
            + [_IMG_CTX_ID] * 3
            + [_IMG_END, 88, _IMG_START]
            + [_IMG_CTX_ID] * 2
            + [_IMG_END, 77],
            dtype=torch.long,
        )
        runtime = _make_runtime(
            past_seen_token_num=4,
            chunk_end_pos=9,
            prompt_len=len(full_context),
        )
        param = _make_mm_param("video", evs_ids, runtime=runtime)
        num_tokens_in_videos = [torch.tensor([3, 2])]
        generation_tail = torch.tensor([700, 701], dtype=torch.long)
        input_ids = torch.cat([torch.zeros(5, dtype=torch.long), generation_tail.clone()])

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        expected_context_chunk = full_context[4:9]
        assert result.shape == input_ids.shape
        assert (result[: len(expected_context_chunk)] == expected_context_chunk).all()
        assert (result[len(expected_context_chunk) :] == generation_tail).all()
        assert runtime.num_cached_mm_tokens == 2
        assert runtime.num_mm_tokens_in_chunk == 2
        assert runtime.total_embeds_in_request == 5

    def test_chunked_prefill_first_chunk_can_be_shorter_than_full_context(self):
        """A full EVS context longer than input_ids must not be assigned wholesale."""
        model = _make_merge_model()
        evs_ids = torch.tensor(
            [
                _TEXT_TOKEN,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                _TEXT_TOKEN,
            ],
            dtype=torch.long,
        )
        full_context = torch.tensor(
            [_TEXT_TOKEN, _IMG_START]
            + [_IMG_CTX_ID] * 5
            + [_IMG_END, _IMG_START]
            + [_IMG_CTX_ID] * 4
            + [_IMG_END, _TEXT_TOKEN],
            dtype=torch.long,
        )
        runtime = _make_runtime(
            past_seen_token_num=0,
            chunk_end_pos=4,
            prompt_len=len(full_context),
        )
        param = _make_mm_param("video", evs_ids, runtime=runtime)
        num_tokens_in_videos = [torch.tensor([5, 4])]
        input_ids = torch.zeros(4, dtype=torch.long)

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        assert result.shape == input_ids.shape
        assert (result == full_context[:4]).all()
        assert runtime.num_cached_mm_tokens == 0
        assert runtime.num_mm_tokens_in_chunk == 2
        assert runtime.total_embeds_in_request == 9

    def test_text_only_before_evs_video_no_clobber(self):
        """A text-only context request before the EVS video must not be clobbered."""
        model = _make_merge_model()
        # Single tubelet placeholder -> [IMG_START, IMG_CTX*3, IMG_END] = 5 tokens.
        evs_ids = torch.tensor([_IMG_START, _VIDEO_CTX_ID, _IMG_END], dtype=torch.long)
        param = _make_mm_param("video", evs_ids, input_ids_start_offset=4)
        num_tokens_in_videos = [torch.tensor([3])]
        # batch: [A text-only(4)][B video chunk(5)][decode(2)]
        text_prefix = torch.tensor([101, 102, 103, 104], dtype=torch.long)
        decode_tail = torch.tensor([900, 901], dtype=torch.long)
        input_ids = torch.cat(
            [text_prefix.clone(), torch.zeros(5, dtype=torch.long), decode_tail.clone()]
        )

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        expected_video = torch.tensor(
            [_IMG_START] + [_IMG_CTX_ID] * 3 + [_IMG_END], dtype=torch.long
        )
        assert (result[:4] == text_prefix).all()
        assert (result[4:9] == expected_video).all()
        assert (result[9:] == decode_tail).all()

    def test_text_only_after_evs_video_no_clobber(self):
        """A text-only context request after the EVS video must not be clobbered."""
        model = _make_merge_model()
        evs_ids = torch.tensor([_IMG_START, _VIDEO_CTX_ID, _IMG_END], dtype=torch.long)
        param = _make_mm_param("video", evs_ids, input_ids_start_offset=0)
        num_tokens_in_videos = [torch.tensor([3])]
        # batch: [A video chunk(5)][B text-only(3)][decode(1)]
        text_suffix = torch.tensor([201, 202, 203], dtype=torch.long)
        decode_tail = torch.tensor([900], dtype=torch.long)
        input_ids = torch.cat(
            [torch.zeros(5, dtype=torch.long), text_suffix.clone(), decode_tail.clone()]
        )

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        expected_video = torch.tensor(
            [_IMG_START] + [_IMG_CTX_ID] * 3 + [_IMG_END], dtype=torch.long
        )
        assert (result[:5] == expected_video).all()
        assert (result[5:8] == text_suffix).all()
        assert (result[8:] == decode_tail).all()

    def test_multiple_evs_requests_with_text_only_interspersed(self):
        """Multimodal requests write their own spans with text-only requests between."""
        model = _make_merge_model()
        # B: video, single tubelet placeholder -> 5-token span after expansion.
        video_evs = torch.tensor([_IMG_START, _VIDEO_CTX_ID, _IMG_END], dtype=torch.long)
        # D: image, 4-token passthrough (distinct from any special token id).
        image_evs = torch.tensor([60, 61, 62, 63], dtype=torch.long)
        # batch: [A text-only(3)][B video(5)][C text-only(2)][D image(4)][decode(1)]
        b_param = _make_mm_param("video", video_evs, input_ids_start_offset=3)
        d_param = _make_mm_param("image", image_evs, input_ids_start_offset=10)
        num_tokens_in_videos = [torch.tensor([3]), image_evs]
        a_text = torch.tensor([1, 2, 3], dtype=torch.long)
        c_text = torch.tensor([4, 5], dtype=torch.long)
        decode = torch.tensor([900], dtype=torch.long)
        input_ids = torch.cat(
            [
                a_text.clone(),
                torch.zeros(5, dtype=torch.long),
                c_text.clone(),
                torch.zeros(4, dtype=torch.long),
                decode.clone(),
            ]
        )

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [b_param, d_param], input_ids
        )

        expected_b = torch.tensor([_IMG_START] + [_IMG_CTX_ID] * 3 + [_IMG_END], dtype=torch.long)
        assert (result[0:3] == a_text).all()
        assert (result[3:8] == expected_b).all()
        assert (result[8:10] == c_text).all()
        assert (result[10:14] == image_evs).all()
        assert (result[14:] == decode).all()

    def test_chunked_prefill_with_preceding_text_only(self):
        """Chunked prefill with a preceding text-only request writes only the chunk."""
        model = _make_merge_model()
        evs_ids = torch.tensor(
            [
                _TEXT_TOKEN,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                88,
                _IMG_START,
                _VIDEO_CTX_ID,
                _IMG_END,
                77,
            ],
            dtype=torch.long,
        )
        full_context = torch.tensor(
            [_TEXT_TOKEN, _IMG_START]
            + [_IMG_CTX_ID] * 3
            + [_IMG_END, 88, _IMG_START]
            + [_IMG_CTX_ID] * 2
            + [_IMG_END, 77],
            dtype=torch.long,
        )
        runtime = _make_runtime(
            past_seen_token_num=4,
            chunk_end_pos=9,
            prompt_len=len(full_context),
        )
        # 3-token text-only context request precedes the video; the video's
        # current chunk (full_context[4:9], 5 tokens) starts at flattened offset 3.
        param = _make_mm_param("video", evs_ids, runtime=runtime, input_ids_start_offset=3)
        num_tokens_in_videos = [torch.tensor([3, 2])]
        text_prefix = torch.tensor([101, 102, 103], dtype=torch.long)
        generation_tail = torch.tensor([700, 701], dtype=torch.long)
        input_ids = torch.cat(
            [text_prefix.clone(), torch.zeros(5, dtype=torch.long), generation_tail.clone()]
        )

        result = NemotronHMultimodalModel.merge_evs_mm_embeds(
            model, num_tokens_in_videos, [param], input_ids
        )

        expected_chunk = full_context[4:9]
        assert (result[:3] == text_prefix).all()
        assert (result[3:8] == expected_chunk).all()
        assert (result[8:] == generation_tail).all()
        assert runtime.num_cached_mm_tokens == 2
        assert runtime.num_mm_tokens_in_chunk == 2
        assert runtime.total_embeds_in_request == 5


class TestProcessVideoPromptsEvs:
    """Verify the EVS token-ID output of _process_video_prompts."""

    def _make_evs_processor(self, num_tubelets_frames=4, T=2):
        """Create a processor with video_pruning_rate > 0 and temporal compression."""
        proc = _make_processor(
            max_num_patches=256,
            min_num_patches=4,
            video_target_num_patches=256,
        )
        proc.video_pruning_rate = 0.5
        proc.video_temporal_patch_size = T
        proc.video_target_num_patches = 256
        proc._add_video_prefix = False
        return proc

    @pytest.mark.parametrize("num_seps", [2, 3, 5, 7])
    def test_placeholder_count_matches_tubelets(self, num_seps):
        proc = self._make_evs_processor()
        separators = [f"Frame {i + 1}: " for i in range(num_seps)]
        num_tokens = [[11] * num_seps]

        _, evs_ids = proc._process_video_prompts(
            split_text_prompt=["Start ", " end"],
            num_tokens_per_frame_lst=num_tokens,
            frame_separators_lst=[separators],
        )

        placeholder_count = (evs_ids == proc.video_context_token_id).sum().item()
        assert placeholder_count == num_seps


class TestEvsVideoContextTokenId:
    @staticmethod
    def _make_model(video_context_token_id: int | None) -> NemotronHMultimodalModel:
        config = transformers.PretrainedConfig(
            llm_config=SimpleNamespace(vocab_size=1024),
            img_context_token_id=_IMG_CTX_ID,
            video_context_token_id=video_context_token_id,
            sound_context_token_id=None,
        )
        model_config = ModelConfig(pretrained_config=config, video_pruning_rate=0.5)
        with (
            mock.patch.object(NemotronHMultimodalModel, "_update_config_for_quantization"),
            mock.patch.object(NemotronHMultimodalModel, "post_config"),
            mock.patch(
                "tensorrt_llm._torch.models.modeling_nemotron_h_multimodal."
                "AutoModelForCausalLM.from_config",
                return_value=torch.nn.Module(),
            ),
        ):
            return NemotronHMultimodalModel(model_config)

    @pytest.mark.parametrize("token_id", [None, 0, 21])
    def test_processor_and_model_resolve_same_video_id(self, token_id: int | None) -> None:
        processor = _make_processor(video_context_token_id=token_id)
        model = self._make_model(token_id)

        assert isinstance(processor.video_context_token_id, int)
        assert processor.video_context_token_id == model.video_context_token_id
        if token_id is None:
            assert processor.video_context_token_id < 0
        else:
            assert processor.video_context_token_id == token_id
        assert processor.config.video_context_token_id == token_id
        assert model.config.video_context_token_id == token_id

    @pytest.mark.parametrize(
        "prompt_path,retained_counts,chunked",
        [
            pytest.param("text", (2, 1), False, id="text-full"),
            pytest.param("single_token", (2, 1), False, id="single-token-full"),
            pytest.param("multi_token", (3, 0), False, id="multi-token-zero-retention"),
            pytest.param("multi_token", (2, 1), True, id="multi-token-chunked"),
        ],
    )
    def test_missing_video_id_round_trip(
        self, prompt_path: str, retained_counts: tuple[int, int], chunked: bool
    ) -> None:
        processor = _make_processor(video_context_token_id=None, video_temporal_patch_size=2)
        processor.video_pruning_rate = 0.5
        processor._add_video_prefix = False
        tokenized_parts = {
            "before ": [100, 101],
            " after": [102],
            "frame A": [103],
            "frame B": [104],
        }
        processor.tokenizer.encode.side_effect = lambda text, **kwargs: tokenized_parts[text]
        separators = [["frame A", "frame B"]]

        if prompt_path == "text":
            _, evs_ids = processor._process_video_prompts(
                ["before ", " after"], [[3, 0]], separators
            )
        else:
            placeholder = [600] if prompt_path == "single_token" else [600, 601, 602]
            processor._video_placeholder_token_ids = placeholder
            processor.tokenizer.decode.return_value = "before <video> after"
            processor._compute_token_numbers_per_video = mock.Mock(return_value=[[3, 0]])
            processor._get_frame_separators = mock.Mock(return_value=separators)
            frames = [Image.new("RGB", (32, 32)) for _ in range(4)]
            expanded, evs_ids = processor._expand_video_placeholders_in_token_ids(
                [100, 101, *placeholder, 102], [7], {"video": [frames]}
            )
            assert all(token >= 0 for token in expanded)
            assert expanded.count(_IMG_CTX_ID) == 3

        assert evs_ids is not None
        assert evs_ids.tolist() == [100, 101, 103, 500, -1, 501, 104, 500, -1, 501, 102]
        expected = torch.tensor(
            [100, 101, 103, 500]
            + [_IMG_CTX_ID] * retained_counts[0]
            + [501, 104, 500]
            + [_IMG_CTX_ID] * retained_counts[1]
            + [501, 102]
        )
        runtime = _make_runtime(4, 10, len(expected)) if chunked else None
        expected_chunk = expected[4:10] if chunked else expected
        param = _make_mm_param("video", evs_ids, runtime=runtime, input_ids_start_offset=2)
        input_ids = torch.tensor([700, 701] + [0] * len(expected_chunk) + [702])
        model = self._make_model(None)

        result = model.merge_evs_mm_embeds([torch.tensor(retained_counts)], [param], input_ids)

        assert result.tolist() == [700, 701, *expected_chunk.tolist(), 702]
        assert (result >= 0).all()
        if runtime is not None:
            assert runtime.total_embeds_in_request == 3

    @staticmethod
    def _make_forward_model(token_id: int | None) -> NemotronHMultimodalModel:
        model = TestEvsVideoContextTokenId._make_model(token_id)
        model.llm.model = torch.nn.Module()
        model.llm.model.embed_tokens = torch.nn.Embedding(128, 2)
        with torch.no_grad():
            values = torch.arange(128, dtype=torch.float32)
            model.llm.model.embed_tokens.weight.copy_(torch.stack([values, -values], dim=1))
        model.llm.forward = mock.Mock(return_value=torch.zeros(1, 2))
        return model

    @pytest.mark.parametrize("token_id", [None, 21])
    @pytest.mark.parametrize("chunked", [False, True])
    def test_forward_uses_post_evs_embedding_positions(
        self, token_id: int | None, chunked: bool
    ) -> None:
        model = self._make_forward_model(token_id)
        model.video_pruning_rate = 0.25
        marker = model.video_context_token_id
        evs_ids = torch.tensor([1, marker, 2, marker, 3])
        num_ctx_tokens = 4 if chunked else 6
        runtime = _make_runtime(0, num_ctx_tokens, 6) if chunked else None
        param = _make_mm_param("video", evs_ids, runtime=runtime)
        param.multimodal_data["video"]["pixel_values"] = torch.zeros(1)
        param.multimodal_data["num_tokens_in_video"] = torch.tensor([2, 1])
        dummy_context = torch.tensor([1, _IMG_CTX_ID, _IMG_CTX_ID, _IMG_CTX_ID, 2, 3])
        context = dummy_context[:num_ctx_tokens]
        # A generated image-token ID is text, even while another request prefills video.
        input_ids = torch.cat([context, torch.tensor([_IMG_CTX_ID])])
        mm_indices = torch.where(context == _IMG_CTX_ID)[0]
        text_indices = torch.cat(
            [torch.where(context != _IMG_CTX_ID)[0], torch.tensor([num_ctx_tokens])]
        )
        embeddings = torch.tensor([[1000.0, 1001.0], [2000.0, 2001.0], [3000.0, 3001.0]])
        metadata = SimpleNamespace(num_contexts=1, num_generations=1, num_ctx_tokens=num_ctx_tokens)

        with (
            mock.patch.object(model, "_check_encoders_exist"),
            mock.patch(
                "tensorrt_llm._torch.models.modeling_nemotron_h_multimodal.get_multimodal_embeddings",
                return_value=[embeddings],
            ),
        ):
            model.forward(
                metadata,
                input_ids=input_ids,
                multimodal_params=[param],
                mm_token_indices=mm_indices,
                text_token_indices=text_indices,
            )

        expected_context = torch.tensor(
            [
                [1.0, -1.0],
                [1000.0, 1001.0],
                [2000.0, 2001.0],
                [2.0, -2.0],
                [3000.0, 3001.0],
                [3.0, -3.0],
            ]
        )[:num_ctx_tokens]
        expected = torch.cat([expected_context, torch.tensor([[20.0, -20.0]])])
        actual = model.llm.forward.call_args.kwargs["inputs_embeds"]
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("modality,pruning_rate", [("image", 0.5), ("video", 0.0)])
    def test_forward_preserves_indices_without_evs_video_rewrite(
        self, modality: str, pruning_rate: float
    ) -> None:
        model = self._make_forward_model(None)
        model.video_pruning_rate = pruning_rate
        input_ids = torch.tensor([1, _IMG_CTX_ID, 2, _IMG_CTX_ID])
        param = _make_mm_param(modality, input_ids[:3])
        param.multimodal_data[modality]["pixel_values"] = torch.zeros(1)
        mm_indices = torch.tensor([1])
        text_indices = torch.tensor([0, 2, 3])
        metadata = SimpleNamespace(num_contexts=1, num_generations=1, num_ctx_tokens=3)
        with (
            mock.patch.object(model, "_check_encoders_exist"),
            mock.patch(
                "tensorrt_llm._torch.models.modeling_nemotron_h_multimodal.get_multimodal_embeddings",
                return_value=[torch.tensor([[1000.0, 1001.0]])],
            ),
            mock.patch(
                "tensorrt_llm._torch.models.modeling_nemotron_h_multimodal.fuse_input_embeds",
                wraps=fuse_input_embeds,
            ) as fuse,
        ):
            model.forward(
                metadata,
                input_ids=input_ids,
                multimodal_params=[param],
                mm_token_indices=mm_indices,
                text_token_indices=text_indices,
            )
        assert fuse.call_args.kwargs["mm_token_indices"] is mm_indices
        assert fuse.call_args.kwargs["text_token_indices"] is text_indices


# --- Parameters for TestAudioTokenCountPrediction ---
_ORIG_SAMPLE_RATES = [8000, 22050, 44100, 48000]
# Make them odd numbers so we don't always have perfect dividers of the original sampling rate.
_TARGET_SAMPLE_RATES = [8003, 16007]

# Hop-length boundary values specific to each sample rate.
_SR_SPECIFIC_LENGTHS = {
    # hop ~= 80 orig samples at 8 kHz
    8000: [*range(79, 83), *range(239, 243)],
    # hop ~= 220.5 orig samples at 22.05 kHz
    22050: [*range(219, 224), *range(440, 444)],
    # hop ~= 441 orig samples at 44.1 kHz
    44100: [*range(439, 444), *range(880, 885)],
    # hop ~= 480 orig samples at 48 kHz
    48000: [*range(478, 483), *range(959, 963)],
}

# Each (orig_sr, target_sr, audio_length) triple combines:
# - common small/medium/large lengths + SR-specific hop-length boundaries
# - scaled by `multiplier * orig_sr` to exercise multi-second durations
_PREDICTION_PARAMS = sorted(
    set(
        (orig_sr, target_sr, mult * orig_sr + base_len)
        for orig_sr in _ORIG_SAMPLE_RATES
        for target_sr in _TARGET_SAMPLE_RATES
        for base_len in sorted(
            set(
                [
                    # Small values
                    3,
                    17,
                    89,
                    # Medium / large
                    511,
                    1023,
                    2113,
                    8017,
                    16023,
                    47923,
                ]
                + _SR_SPECIFIC_LENGTHS[orig_sr]
            )
        )
        for mult in (0, 3)
    )
)


@pytest.mark.skipif(not importlib.util.find_spec("librosa"), reason="librosa not installed")
class TestAudioTokenCountPrediction:
    """Verify that estimated audio token count matches that after actual processing."""

    @pytest.mark.parametrize("orig_sr, target_sr, audio_length", _PREDICTION_PARAMS)
    def test_prediction_matches_actual(self, orig_sr, target_sr, audio_length):
        proc = _make_audio_processor(
            extractor_overrides={"sampling_rate": target_sr},
        )
        extractor = proc._audio_extractor

        audio_data = np.random.randn(audio_length).astype(np.float32)

        # Compute the count used for audio embedded inside a video.
        predicted = proc._get_num_tokens_per_audio(audio=(audio_data, orig_sr))

        # Path 2: actual resampling then token count.
        [resampled] = proc._resample_audios([(audio_data, orig_sr)], target_sr)
        actual = extractor.audio_token_count(len(resampled))

        assert predicted == actual, (
            f"orig_sr={orig_sr}, target_sr={target_sr}, audio_length={audio_length}: "
            f"predicted={predicted} != actual={actual}. "
            f"ceil_length={math.ceil(audio_length * target_sr / orig_sr)}, "
            f"resampled_length={len(resampled)}"
        )


# ---------------------------------------------------------------------------
# Tokenized+MM fast path tests
# ---------------------------------------------------------------------------


def _make_fast_path_processor(**overrides):
    """Create a processor with predictable single-token special token IDs.

    The default mock tokenizer returns list(range(len(text))), which makes
    multi-char tokens map to multi-element lists.  For expansion tests we
    override the pre-tokenized ID lists so that <img>, </img>, etc. are each
    represented by a single, distinct integer.

    We pick IDs outside the printable-ASCII `ord(c)` range (0-127) so that
    tests which override `tokenizer.encode` with ord-based mocks (e.g. the
    text-level path tests) don't produce spurious img_start/img_end IDs
    from letters in frame separators like "Frame" (`ord('e') == 101`).
    """
    proc = _make_processor(**overrides)
    # Override pre-tokenized special token ID lists to single-element lists.
    proc._img_start_token_ids = [500]
    proc._img_end_token_ids = [501]
    proc._img_context_token_ids = [proc.img_context_token_id]  # 20
    # Collapse the `<video>` placeholder to a single-ID pattern for tests so
    # the existing single-token prompts (e.g. [1, 2, vid_ctx, 3]) still match.
    # Real tokenizers may produce multi-token BPE for `<video>`; the
    # TestExpandVideoPlaceholdersMultiToken suite exercises that case.
    proc._video_placeholder_token_ids = [proc.video_context_token_id]  # 21
    proc.image_start_token_id = 500
    proc.image_end_token_id = 501
    return proc


def _make_fast_path_audio_processor(**overrides):
    """Audio-enabled processor with predictable special token IDs."""
    proc = _make_audio_processor(**overrides)
    proc._img_start_token_ids = [500]
    proc._img_end_token_ids = [501]
    proc._video_placeholder_token_ids = [proc.video_context_token_id]
    proc.image_start_token_id = 500
    proc.image_end_token_id = 501
    # Audio special token IDs.
    proc._sound_context_token_id = 30
    proc._sound_start_token_id = 200
    proc._sound_end_token_id = 201
    return proc


class TestGetTextWithMMPlaceholders:
    @pytest.mark.parametrize(
        "mm_counts, expected",
        [
            pytest.param({"image": 1}, "<image>", id="single_image"),
            pytest.param({"image": 3}, "<image><image><image>", id="multiple_images"),
            pytest.param({"video": 1}, "<video>", id="single_video"),
            pytest.param({}, "", id="empty"),
        ],
    )
    def test_image_video_and_empty(self, mm_counts, expected):
        proc = _make_fast_path_processor()
        assert proc.get_text_with_mm_placeholders(mm_counts) == expected

    def test_single_audio(self):
        # Kept separate: audio requires `_make_fast_path_audio_processor` (a
        # different factory that wires up `sound_config`).
        proc = _make_fast_path_audio_processor()
        assert proc.get_text_with_mm_placeholders({"audio": 1}) == AUDIO_PLACEHOLDER


class TestExpandImagePlaceholders:
    # Placeholder IDs are referenced as literals (20=img_ctx, 500/501=start/end)
    # to keep the parametrize tables readable. See `_make_fast_path_processor`.
    @pytest.mark.parametrize(
        "prompt, num_mm_tokens, expected",
        [
            pytest.param(
                [1, 2, 20, 3, 4],
                [12],  # 1 (start) + 10 (context) + 1 (end)
                [1, 2, 500] + [20] * 10 + [501, 3, 4],
                id="single_image",
            ),
            pytest.param(
                [1, 20, 2, 20, 3],
                [7, 7],  # each: 1 start + 5 context + 1 end
                [1, 500] + [20] * 5 + [501, 2, 500] + [20] * 5 + [501, 3],
                id="multiple_images",
            ),
        ],
    )
    def test_happy_path(self, prompt, num_mm_tokens, expected):
        proc = _make_fast_path_processor()
        assert proc._expand_image_placeholders_in_token_ids(prompt, num_mm_tokens) == expected

    @pytest.mark.parametrize(
        "prompt, num_mm_tokens, match",
        [
            pytest.param([20, 20], [5], "More image placeholder", id="more_placeholders"),
            pytest.param([20], [5, 5], "Expected 2 image placeholders", id="fewer_placeholders"),
        ],
    )
    def test_mismatch_raises(self, prompt, num_mm_tokens, match):
        proc = _make_fast_path_processor()
        with pytest.raises(ValueError, match=match):
            proc._expand_image_placeholders_in_token_ids(prompt, num_mm_tokens)


class TestExpandAudioPlaceholders:
    # Literals: 30=snd_ctx, 200/201=sound_start/end. See `_make_fast_path_audio_processor`.
    @pytest.mark.parametrize(
        "prompt, num_mm_tokens, expected",
        [
            pytest.param(
                [1, 2, 30, 3],
                [10],  # 1 start + 8 context + 1 end
                [1, 2, 200] + [30] * 8 + [201, 3],
                id="single_audio",
            ),
            pytest.param(
                [30, 5, 30],
                [6, 8],
                [200] + [30] * 4 + [201, 5, 200] + [30] * 6 + [201],
                id="multiple_audios",
            ),
        ],
    )
    def test_happy_path(self, prompt, num_mm_tokens, expected):
        proc = _make_fast_path_audio_processor()
        assert proc._expand_audio_placeholders_in_token_ids(prompt, num_mm_tokens) == expected

    def test_mismatch_raises(self):
        proc = _make_fast_path_audio_processor()
        snd_ctx = proc._sound_context_token_id
        with pytest.raises(ValueError, match="More audio placeholder"):
            proc._expand_audio_placeholders_in_token_ids([snd_ctx, snd_ctx], [5])


class TestExpandVideoPlaceholders:
    @staticmethod
    def _make_video_processor():
        """Non-dynamic processor with video_target_num_patches for simple math."""
        proc = _make_fast_path_processor(
            video_target_num_patches=None,
        )
        # With video_target_num_patches=None, image_size=512, patch_size=16,
        # downsample_ratio=0.5: tokens_per_frame = (512/16)^2 * 0.5^2 = 256.
        # video_size = [num_frames, 1, 512, 512]
        # _add_video_prefix should be True for fallback path.
        proc._add_video_prefix = False  # disable to simplify test
        proc.video_pruning_rate = 0
        proc.video_temporal_patch_size = 1
        return proc

    def test_single_video_no_metadata(self):
        proc = self._make_video_processor()
        vid_ctx = proc.video_context_token_id  # 21
        img_ctx = proc.img_context_token_id  # 20
        prompt = [1, 2, vid_ctx, 3]
        num_frames = 2

        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=None)]}

        # tokens_per_frame = 256, so total MM tokens per video =
        # num_frames * (256 + 2) = 2 * 258 = 516
        total_mm = num_frames * (256 + 2)

        expanded, evs_ids = proc._expand_video_placeholders_in_token_ids(
            prompt, [total_mm], mm_data
        )

        # No EVS -> evs_ids must be None.
        assert evs_ids is None

        # Should start with [1, 2], end with [3].
        assert expanded[:2] == [1, 2]
        assert expanded[-1] == 3

        # Count img_context tokens: should be 2 * 256 = 512.
        ctx_count = expanded.count(img_ctx)
        assert ctx_count == num_frames * 256

        # Count img_start tokens: should be 2 (one per frame).
        start_count = expanded.count(500)
        assert start_count == num_frames

        # Count img_end tokens: should be 2.
        end_count = expanded.count(501)
        assert end_count == num_frames

    def test_missing_mm_data_raises(self):
        proc = self._make_video_processor()
        vid_ctx = proc.video_context_token_id
        with pytest.raises(ValueError, match="requires multi_modal_data"):
            proc._expand_video_placeholders_in_token_ids([vid_ctx], [100], None)


class TestExpandVideoPlaceholdersMultiToken:
    """Exercise the realistic case where `<video>` BPE-decomposes into multiple
    tokens (e.g. [1060, 24073, 1062] for the Nemotron Nano tokenizer). This is
    what production hits — `<video>` is typically NOT registered as an added
    special token, so `video_context_token_id` is never what the tokenizer
    produces from the user's prompt text.

    With length-based dispatch, `len(_video_placeholder_token_ids) > 1` always
    goes through the text-level (decode/split/re-encode) path — token-level
    matching is unreliable here because BPE can merge the placeholder's last
    token with the following character."""

    @staticmethod
    def _make_video_processor_multi_token():
        proc = _make_fast_path_processor(video_target_num_patches=None)
        proc._add_video_prefix = False
        proc.video_pruning_rate = 0
        proc.video_temporal_patch_size = 1
        # Simulate realistic BPE decomposition: "<video>" -> three tokens.
        proc._video_placeholder_token_ids = [1060, 24073, 1062]
        return proc

    def test_text_level_path_when_bpe_merges_trailing_context(self):
        """Simulate the production scenario: `<video>` tokenizes to one pattern
        in isolation (e.g. [1060, 24073, 1062]) but the tokens in the actual
        prompt end with a DIFFERENT ID (e.g. [1060, 24073, 3318]) because BPE
        merged `>` with the following newline/whitespace. The text-level path
        must handle this correctly (length-based dispatch routes all multi-
        token placeholders here)."""
        proc = self._make_video_processor_multi_token()
        img_ctx = proc.img_context_token_id

        # Patch the mock tokenizer to (a) decode back to a text that contains
        # `<video>` and (b) re-encode that text stably. We simulate a tokenizer
        # that produces [1060, 24073, 3318] in context but splits <video> into
        # [1060, 24073, 1062] in isolation.
        def mock_decode(ids, **kw):
            # Deterministic: represent any ID as its string form, and emit the
            # literal string "<video>" whenever we see the "in-context" trio.
            text_parts = []
            i = 0
            while i < len(ids):
                if ids[i : i + 3] == [1060, 24073, 3318]:
                    text_parts.append("<video>\n")
                    i += 3
                else:
                    text_parts.append(f"T{ids[i]} ")
                    i += 1
            return "".join(text_parts)

        def mock_encode(text, **kw):
            # Our test prompt decodes to "T1 T2 <video>\nT3 "; we re-encode by
            # splitting on `<video>` and emitting a marker per token.
            if kw.get("return_tensors") == "pt":
                return torch.tensor(list(range(len(text)))).unsqueeze(0)
            return [ord(c) % 1000 for c in text]

        proc.tokenizer.decode = mock_decode
        proc.tokenizer.encode = mock_encode

        # Prompt contains the "in-context" BPE tokenization [1060, 24073, 3318],
        # NOT the "isolation" pattern [1060, 24073, 1062]. Length-based
        # dispatch (len > 1) routes through the text-level path regardless.
        prompt = [1, 2, 1060, 24073, 3318, 3]
        num_frames = 2
        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=None)]}
        total_mm = num_frames * (256 + 2)

        expanded, evs_ids = proc._expand_video_placeholders_in_token_ids(
            prompt, [total_mm], mm_data
        )
        # Still no EVS -> evs_ids must be None.
        assert evs_ids is None

        # MM token counts should match.
        assert expanded.count(img_ctx) == num_frames * 256
        assert expanded.count(500) == num_frames  # img_start
        assert expanded.count(501) == num_frames  # img_end

    def test_text_level_count_mismatch_raises(self):
        """If the decoded text has a different number of `<video>` occurrences
        than `mm_data["video"]`, the text-level path must raise a clear error."""
        proc = self._make_video_processor_multi_token()
        # Decoded text has zero `<video>` substrings.
        proc.tokenizer.decode = lambda ids, **kw: "no placeholder here"
        prompt = [1, 2, 3, 4]
        frames = [Image.new("RGB", (512, 512)) for _ in range(2)]
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=None)]}
        with pytest.raises(ValueError, match="contains 0 '<video>' placeholders"):
            proc._expand_video_placeholders_in_token_ids(prompt, [516], mm_data)


class TestExpandVideoPlaceholdersEVS:
    """Tests for the EVS (video pruning) path in the tokenized+MM fast path.

    Mirrors the non-fast-path behavior in `_process_video_prompts`: when
    `video_pruning_rate > 0`, `_expand_video_placeholders_in_token_ids`
    returns a tuple `(expanded_ids, evs_ids_tensor)` where `evs_ids_tensor`
    has one `video_context_token_id` per tubelet (wrapped with
    `<img>`/`</img>`), to be consumed by `merge_evs_mm_embeds` at forward
    time.
    """

    @staticmethod
    def _make_evs_video_processor():
        """Video processor with EVS enabled and a mocked
        `_compute_token_numbers_per_video` so tests don't depend on the
        full EVS retention-count math."""
        proc = _make_fast_path_processor(video_target_num_patches=None)
        proc._add_video_prefix = False
        proc.video_pruning_rate = 0.5
        proc.video_temporal_patch_size = 1
        # Pretend EVS will pre-budget 100 tokens to the first tubelet and 0
        # to the rest (this is the dummy shape the non-fast-path also uses).
        proc._compute_token_numbers_per_video = mock.Mock(return_value=[[100, 0, 0]])
        return proc

    def test_evs_token_level_returns_evs_ids_tensor(self):
        """Token-level match path: the `<video>` subsequence is present in
        `prompt_token_ids`, both `expanded_ids` and `evs_ids` tensors are
        produced in parallel."""
        proc = self._make_evs_video_processor()
        vid_ctx = proc.video_context_token_id  # 21 (single-ID in tests)
        img_ctx = proc.img_context_token_id  # 20
        num_frames = 3
        total_mm = 100 + 2 * num_frames  # 100 feature tokens + start/end per tubelet

        prompt = [1, 2, vid_ctx, 3]
        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=None)]}

        expanded, evs_ids = proc._expand_video_placeholders_in_token_ids(
            prompt, [total_mm], mm_data
        )

        assert evs_ids is not None
        assert isinstance(evs_ids, torch.Tensor)
        assert evs_ids.dtype == torch.long

        # expanded: 100 img_context tokens in tubelet 1, 0 in tubelets 2/3,
        # plus img_start/end per tubelet.
        assert expanded.count(img_ctx) == 100
        assert expanded.count(500) == num_frames  # img_start per tubelet
        assert expanded.count(501) == num_frames  # img_end per tubelet
        # Surrounding non-MM tokens preserved at head/tail.
        assert expanded[:2] == [1, 2]
        assert expanded[-1] == 3

        # evs_ids: one video_context_token_id per tubelet (3 total),
        # each still wrapped with img_start/end; surrounding text identical.
        evs_list = evs_ids.tolist()
        assert evs_list.count(vid_ctx) == num_frames
        assert evs_list.count(500) == num_frames  # img_start
        assert evs_list.count(501) == num_frames  # img_end
        # evs_ids must have NO img_context_token_id (by design — merge_evs
        # substitutes retained counts at forward time).
        assert img_ctx not in evs_list
        # Surrounding prompt tokens preserved in evs_ids too.
        assert evs_list[:2] == [1, 2]
        assert evs_list[-1] == 3

    def test_evs_text_level_path(self):
        """Text-level path under EVS: multi-token `<video>` placeholder
        dispatches to decode/split/re-encode, which must still produce both
        streams in parallel."""
        proc = self._make_evs_video_processor()
        # Multi-token pattern -> dispatch routes through the text-level path.
        proc._video_placeholder_token_ids = [1060, 24073, 1062]

        # Mock decode/encode to simulate the BPE-merged reality.
        def mock_decode(ids, **kw):
            parts = []
            i = 0
            while i < len(ids):
                if ids[i : i + 3] == [1060, 24073, 3318]:
                    parts.append("<video>\n")
                    i += 3
                else:
                    parts.append(f"T{ids[i]} ")
                    i += 1
            return "".join(parts)

        def mock_encode(text, **kw):
            if kw.get("return_tensors") == "pt":
                return torch.tensor(list(range(len(text)))).unsqueeze(0)
            return [ord(c) % 1000 for c in text]

        proc.tokenizer.decode = mock_decode
        proc.tokenizer.encode = mock_encode

        vid_ctx = proc.video_context_token_id  # 21
        img_ctx = proc.img_context_token_id  # 20
        num_frames = 3

        # Prompt uses the "in-context" pattern (3318), not the "isolation"
        # pattern (1062). Length-based dispatch (len > 1) routes through
        # the text-level path unconditionally.
        prompt = [1, 2, 1060, 24073, 3318, 3]
        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=None)]}
        total_mm = 100 + 2 * num_frames

        expanded, evs_ids = proc._expand_video_placeholders_in_token_ids(
            prompt, [total_mm], mm_data
        )

        assert evs_ids is not None
        assert isinstance(evs_ids, torch.Tensor)

        # MM counts in both streams must match the EVS-dummy shape.
        assert expanded.count(img_ctx) == 100
        assert expanded.count(500) == num_frames  # img_start
        assert expanded.count(501) == num_frames  # img_end

        evs_list = evs_ids.tolist()
        assert evs_list.count(vid_ctx) == num_frames
        assert evs_list.count(500) == num_frames  # img_start
        assert evs_list.count(501) == num_frames  # img_end
        assert img_ctx not in evs_list

    def test_dispatch_returns_evs_ids_in_mm_data_updates(self):
        """Integration test: with EVS on, the dispatch-level
        `expand_prompt_token_ids_for_mm` packages the evs_ids tensor into
        `{"video": {"evs_ids": tensor}}` in the second slot of the tuple."""
        proc = self._make_evs_video_processor()
        vid_ctx = proc.video_context_token_id
        num_frames = 2
        prompt = [1, vid_ctx, 2]
        # Override mock for 2-frame video.
        proc._compute_token_numbers_per_video = mock.Mock(return_value=[[50, 0]])
        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=None)]}
        total_mm = 50 + 2 * num_frames

        _, mm_data_updates = proc.expand_prompt_token_ids_for_mm(
            prompt,
            [total_mm],
            mm_data=mm_data,
        )

        assert mm_data_updates is not None
        assert "video" in mm_data_updates
        assert "evs_ids" in mm_data_updates["video"]
        evs_tensor = mm_data_updates["video"]["evs_ids"]
        assert isinstance(evs_tensor, torch.Tensor)
        assert evs_tensor.dtype == torch.long
        # Expect `num_frames` video_context placeholders in evs_ids.
        assert (evs_tensor == vid_ctx).sum().item() == num_frames


class TestExpandPromptTokenIdsForMM:
    """Integration tests for the top-level dispatch method."""

    def test_dispatches_to_image(self):
        proc = _make_fast_path_processor()
        img_ctx = proc.img_context_token_id
        prompt = [1, img_ctx, 2]
        result, mm_data_updates = proc.expand_prompt_token_ids_for_mm(prompt, [5])
        assert mm_data_updates is None
        assert 500 in result  # img_start_token_id
        assert 501 in result  # img_end_token_id

    def test_dispatches_to_audio(self):
        proc = _make_fast_path_audio_processor()
        snd_ctx = proc._sound_context_token_id
        prompt = [1, snd_ctx, 2]
        result, mm_data_updates = proc.expand_prompt_token_ids_for_mm(prompt, [5])
        assert mm_data_updates is None
        assert 200 in result  # sound_start_token_id
        assert 201 in result  # sound_end_token_id

    def test_evs_dispatch_returns_image_evs_ids_in_mm_data_updates(self):
        proc = _make_fast_path_processor()
        proc.video_pruning_rate = 0.5
        img_ctx = proc.img_context_token_id
        prompt = [1, img_ctx, 2]

        result, mm_data_updates = proc.expand_prompt_token_ids_for_mm(
            prompt,
            [5],
            mm_data={"image": [object()]},
        )

        assert mm_data_updates is not None
        evs_ids = mm_data_updates["image"]["evs_ids"]
        assert isinstance(evs_ids, torch.Tensor)
        assert evs_ids.dtype == torch.long
        assert evs_ids.tolist() == result

    def test_evs_dispatch_returns_audio_evs_ids_in_mm_data_updates(self):
        proc = _make_fast_path_audio_processor()
        proc.video_pruning_rate = 0.5
        snd_ctx = proc._sound_context_token_id
        prompt = [1, snd_ctx, 2]

        result, mm_data_updates = proc.expand_prompt_token_ids_for_mm(
            prompt,
            [5],
            mm_data={"audio": [object()]},
        )

        assert mm_data_updates is not None
        evs_ids = mm_data_updates["audio"]["evs_ids"]
        assert isinstance(evs_ids, torch.Tensor)
        assert evs_ids.dtype == torch.long
        assert evs_ids.tolist() == result

    def test_no_placeholders_returns_unchanged(self):
        proc = _make_fast_path_processor()
        prompt = [1, 2, 3, 4]
        result, mm_data_updates = proc.expand_prompt_token_ids_for_mm(prompt, [])
        assert mm_data_updates is None
        assert result == prompt

    def test_multiple_modalities_raises(self):
        proc = _make_fast_path_audio_processor()
        img_ctx = proc.img_context_token_id
        snd_ctx = proc._sound_context_token_id
        prompt = [img_ctx, snd_ctx]
        with pytest.raises(ValueError, match="multiple modalities"):
            proc.expand_prompt_token_ids_for_mm(prompt, [5, 5])


class TestGetNumTokensPerAudio:
    @pytest.mark.parametrize(
        "wrap_with_sample_rate",
        [
            pytest.param(False, id="bare_array"),
            pytest.param(True, id="tuple_with_matching_sample_rate"),
        ],
    )
    def test_bare_array_and_sample_rate_tuple(self, wrap_with_sample_rate):
        proc = _make_audio_processor()
        audio = np.random.randn(16000).astype(np.float32)
        audio_input = (
            (audio, proc._audio_extractor.sampling_rate) if wrap_with_sample_rate else audio
        )
        expected = proc._audio_extractor.audio_token_count(16000)
        assert proc._get_num_tokens_per_audio(audio=audio_input) == expected

    def test_no_audio_config_raises(self):
        # Kept separate: uses `_make_processor` (no sound_config) — fundamentally
        # different setup from the happy-path cases above.
        proc = _make_processor()
        with pytest.raises(ValueError, match="sound_config"):
            proc._get_num_tokens_per_audio(audio=np.zeros(100))


class TestExpandedVideoLayout:
    """Pruned and full-resolution videos retain each tubelet's framing in the prompt."""

    @pytest.mark.parametrize("video_pruning_rate", [0.0, 0.5])
    def test_video_spans_match_tubelet_features(self, video_pruning_rate):
        proc = _make_nano_processor(
            sound_config=None,
            video_target_num_patches=256,
            video_maintain_aspect_ratio=True,
            video_temporal_patch_size=2,
        )
        proc.video_pruning_rate = video_pruning_rate

        num_frames = 10  # with T=2 -> 5 tubelets
        frames = [Image.new("RGB", (640, 360))] * num_frames
        video_size = proc._compute_video_shape_descriptor(frames)
        per_tubelet = proc._compute_token_numbers_per_video([video_size])[0]
        # With EVS only the first framed part holds embedding slots, so the
        # processor gives the number of framed parts of the video as run counts.
        run_counts = [0, len(per_tubelet)] if video_pruning_rate else None
        layout = _expanded_video_layout(proc, frames, run_counts=run_counts)
        assert layout.multimodal_run_lengths == [count + 2 for count in per_tubelet]
        assert layout.multimodal_embedding_lengths == [sum(per_tubelet)]


class TestMultiTokenWrappersConsistency:
    """All BPE tokens in each multimodal framing sequence belong to its item."""

    @staticmethod
    def _make_multi_token_wrapper_processor():
        """Processor whose <img>/</img> tokenize to multi-element BPE lists.

        Real production tokenizers usually register these as single added
        special tokens, but this exercises the BPE-fallback case the class
        explicitly accounts for in __init__ ("These may be multi-token under
        BPE, so we store the full ID list.").
        """
        proc = _make_processor()
        # Multi-token BPE encodings — chosen to be distinct from
        # img_context_token_id (20), video_context_token_id (21), and any
        # plausible mock-tokenizer text-encoding range.
        proc._img_start_token_ids = [9100, 9101, 9102]
        proc._img_end_token_ids = [9200, 9201]
        proc.image_start_token_id = proc._img_start_token_ids[0]
        proc.image_end_token_id = proc._img_end_token_ids[0]
        return proc

    def test_get_mm_special_token_ids_includes_all_wrapper_tokens(self):
        proc = self._make_multi_token_wrapper_processor()
        special_ids = set(proc.get_mm_special_token_ids().tolist())
        # Every BPE token in the wrapper lists must be present.
        for tok in proc._img_start_token_ids + proc._img_end_token_ids:
            assert tok in special_ids, (
                f"get_mm_special_token_ids missing wrapper token {tok}; "
                f"returned={sorted(special_ids)}"
            )
        # The single-ID alias is no longer authoritative on its own, but it
        # must remain present (it's a member of the full list anyway).
        assert proc.image_start_token_id in special_ids
        assert proc.image_end_token_id in special_ids

    def test_image_span_contains_all_wrapper_tokens(self):
        proc = self._make_multi_token_wrapper_processor()
        prompt = [1, 2, proc.img_context_token_id, 3]
        features = 64
        length = features + len(proc._img_start_token_ids) + len(proc._img_end_token_ids)
        expanded = proc._expand_image_placeholders_in_token_ids(prompt, [length])
        _, layout = proc.find_mm_item_positions(expanded, [("image", 0)], None)
        assert layout.multimodal_run_positions == [2]
        assert layout.multimodal_run_lengths == [length]
        assert layout.multimodal_embedding_lengths == [features]


@pytest.mark.skipif(not importlib.util.find_spec("librosa"), reason="librosa not installed")
class TestFastPathVideoWithExtractedAudio:
    """Video spans include the audio extracted from the same source item."""

    @staticmethod
    def _make_video_audio_processor():
        """Audio-enabled fast-path processor with EVS off and predictable counts.

        With metadata-driven frame separators ("Frame 1 sampled at 0.00 seconds: "
        ~ 33 chars), the default mock encoder `list(range(len(text)))` produces
        token IDs that collide with mm-token IDs like img_context_token_id=20 and
        _sound_context_token_id=30 — leading to spurious mm-token matches in the
        expansion. Shift the encoded range to 1000+ so text tokens never overlap
        with any mm-token id used in this suite (20, 21, 30, 200, 201, 500, 501).
        """
        proc = _make_fast_path_audio_processor(video_target_num_patches=None)
        proc._add_video_prefix = False
        proc.video_pruning_rate = 0
        proc.video_temporal_patch_size = 1

        def shifted_encode(text, **kw):
            ids = [1000 + i for i in range(len(text))]
            if kw.get("return_tensors") == "pt":
                return torch.tensor(ids).unsqueeze(0)
            return ids

        proc.tokenizer.encode = mock.Mock(side_effect=shifted_encode)
        return proc

    @staticmethod
    def _video_metadata(num_frames=2):
        """Build video metadata matching the cv2 video loader.
        `frames_indices` length must equal the actual number of frames passed
        to the processor — otherwise `_get_frame_separators` produces a
        separator list that mismatches `_compute_token_numbers_per_video`'s
        output and the strict zip in the per-tubelet loop fails."""
        return {
            "total_num_frames": num_frames,
            "fps": 30.0,
            "duration": num_frames / 30.0,
            "frames_indices": list(range(num_frames)),
        }

    @staticmethod
    def _audio_data(num_samples=16000, sample_rate=16000):
        """Build structured video audio matching `VideoData.audio`."""
        return AudioData(
            samples=np.random.randn(num_samples).astype(np.float32), sample_rate=sample_rate
        )

    def test_fast_path_appends_audio_tokens_after_video(self):
        """When VideoData carries audio, the per-video expansion must end
        with `<so_start>` + `<so_embedding>` * M + `<so_end>`, where M is the
        Parakeet-extractor's audio_token_count for the resampled audio length."""
        proc = self._make_video_audio_processor()
        vid_ctx = proc.video_context_token_id
        img_ctx = proc.img_context_token_id
        num_frames = 2

        prompt = [1, 2, vid_ctx, 3]
        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        metadata = self._video_metadata(num_frames=num_frames)
        audio = self._audio_data()
        mm_data = {"video": [SimpleNamespace(frames=frames, metadata=metadata, audio=audio)]}

        # Each frame contributes 256 features and two framing tokens.
        per_frame = 256 + 2
        # M audio tokens and the two wrapping tokens.
        audio_total = proc._get_num_tokens_per_audio(audio=(audio.samples, audio.sample_rate)) + 2
        total_mm = num_frames * per_frame + audio_total

        expanded, evs_ids = proc._expand_video_placeholders_in_token_ids(
            prompt, [total_mm], mm_data
        )

        assert evs_ids is None  # EVS disabled
        # Surrounding text preserved.
        assert expanded[:2] == [1, 2]
        assert expanded[-1] == 3

        # The audio block is appended AFTER the video frames, so the last 4
        # tokens of the MM region are: <so_start>, ..., <so_context>, <so_end>, 3.
        # Find audio block boundaries.
        sound_start_id = proc._sound_start_token_id
        sound_end_id = proc._sound_end_token_id
        sound_ctx_id = proc._sound_context_token_id

        assert expanded.count(sound_start_id) == 1
        assert expanded.count(sound_end_id) == 1
        # Audio block must form a single contiguous run between start and end.
        start_idx = expanded.index(sound_start_id)
        end_idx = expanded.index(sound_end_id)
        assert end_idx > start_idx
        audio_context_run = expanded[start_idx + 1 : end_idx]
        assert all(t == sound_ctx_id for t in audio_context_run)
        assert len(audio_context_run) == audio_total - 2  # M context tokens
        # Audio block must come AFTER all video frame tokens (verify the last
        # img_end appears before <so_start>).
        last_img_end = max(i for i, t in enumerate(expanded) if t == 501)
        assert last_img_end < start_idx
        # And no audio tokens before the video region.
        assert expanded.index(img_ctx) < start_idx

    def test_fast_path_no_audio_tokens_when_video_has_no_audio(self):
        """Regression check: video without `audio` must not
        emit any audio token IDs (otherwise we'd inject phantom slots that the
        encoder produces no embeddings for)."""
        proc = self._make_video_audio_processor()
        vid_ctx = proc.video_context_token_id
        num_frames = 2

        prompt = [1, vid_ctx, 2]
        frames = [Image.new("RGB", (512, 512)) for _ in range(num_frames)]
        metadata_no_audio = self._video_metadata(num_frames=num_frames)
        mm_data = {
            "video": [SimpleNamespace(frames=frames, metadata=metadata_no_audio, audio=None)]
        }
        total_mm = num_frames * (256 + 2)

        expanded, _ = proc._expand_video_placeholders_in_token_ids(prompt, [total_mm], mm_data)

        assert proc._sound_start_token_id not in expanded
        assert proc._sound_end_token_id not in expanded
        assert proc._sound_context_token_id not in expanded

    @pytest.mark.parametrize("with_audio", [False, True])
    def test_video_span_includes_extracted_audio(self, with_audio):
        proc = self._make_video_audio_processor()
        frames = [Image.new("RGB", (512, 512))] * 2
        audio = self._audio_data() if with_audio else None
        layout = _expanded_video_layout(proc, frames, self._video_metadata(), audio)
        audio_features = (
            proc._audio_extractor.audio_token_count(len(audio.samples)) if audio is not None else 0
        )
        assert layout.multimodal_embedding_lengths == [512 + audio_features]
        assert layout.multimodal_lengths == [516 + (audio_features + 2 if with_audio else 0)]

    @pytest.mark.parametrize("audio_index", [0, 1])
    def test_evs_video_runs_with_one_audio_stream(self, audio_index):
        proc = _make_fast_path_audio_processor(video_target_num_patches=4)
        proc.video_pruning_rate = 0.5
        tokens = {
            proc.img_context_token: proc.img_context_token_id,
            proc.img_start_token: proc.image_start_token_id,
            proc.img_end_token: proc.image_end_token_id,
            proc._sound_context_token: proc._sound_context_token_id,
            proc._sound_start: proc._sound_start_token_id,
            proc._sound_end: proc._sound_end_token_id,
        }

        def encode(text, **kwargs):
            ids = [tokens.get(part, 100) for part in re.findall(r"<[^>]+>|[^<]+", text)]
            return torch.tensor([ids]) if kwargs.get("return_tensors") == "pt" else ids

        proc.tokenizer.encode.side_effect = encode
        frames = [Image.new("RGB", (64, 64))] * 2
        audio = self._audio_data()
        videos = [
            VideoData(frames, self._video_metadata(), audio=audio if i == audio_index else None)
            for i in range(2)
        ]
        refs = (("video", 0), ("video", 1))
        ids, extra = proc.call_with_token_ids(
            {"prompt_token_ids": [21, 55, 21], "multi_modal_data": {"video": videos}}, None
        )
        metadata = proc.get_mm_item_metadata(ids, extra["multimodal_data"])
        _, layout = proc.find_mm_item_positions(
            ids, refs, metadata, item_run_cu_offsets=extra.get("multimodal_item_run_cu_offsets")
        )
        assert layout.multimodal_item_run_cu_offsets == [0, 2, 4]
        lengths = layout.multimodal_embedding_lengths
        audio_features = proc._audio_extractor.audio_token_count(len(audio.samples))
        assert lengths[audio_index] - lengths[1 - audio_index] == audio_features

    @staticmethod
    def _make_evs_processor() -> NemotronHMultimodalInputProcessor:
        proc = _make_fast_path_audio_processor(video_target_num_patches=4)
        proc.video_pruning_rate = 0.5
        tokens = {proc.img_context_token: 20, proc.img_start_token: 500, proc.img_end_token: 501}

        def encode(text, **kwargs):
            ids = [tokens.get(part, 100) for part in re.findall(r"<[^>]+>|[^<]+", text)]
            return torch.tensor([ids]) if kwargs.get("return_tensors") == "pt" else ids

        proc.tokenizer.encode.side_effect = encode
        return proc

    def test_evs_requires_payload_order_for_same_shape_videos(self) -> None:
        process = create_input_processor_with_hash(self._make_evs_processor())
        videos = [
            VideoData([Image.new("RGB", (64, 64), color)] * 2, self._video_metadata())
            for color in ("red", "blue")
        ]
        order = [{"modality": "video", "index": i} for i in (0, 1)]
        request = {
            "prompt_token_ids": [21, 55, 21],
            "multi_modal_data": {"video": videos},
            "mm_item_order": order,
        }
        _, extra = process(request, None)
        assert extra["multimodal_input"].multimodal_item_run_cu_offsets == [0, 2, 4]
        order.reverse()
        with pytest.raises(ValueError, match="prompt item order"):
            process(request, None)

    def test_one_evs_video_is_placed_by_its_run_count(self):
        proc = self._make_evs_processor()
        video = VideoData([Image.new("RGB", (64, 64))] * 2, self._video_metadata())
        ids, extra = proc.call_with_token_ids(
            {"prompt_token_ids": [21], "multi_modal_data": {"video": [video]}}, None
        )
        refs = (("video", 0),)
        metadata = proc.get_mm_item_metadata(ids, extra["multimodal_data"])
        counts = extra.get("multimodal_item_run_cu_offsets")
        _, layout = proc.find_mm_item_positions(ids, refs, metadata, item_run_cu_offsets=counts)
        assert layout.multimodal_item_run_cu_offsets == [0, 2]
        # A framing token typed apart from the two frames is not a run of the video.
        typed = [500, 100, *ids]
        assert (
            proc.find_mm_item_positions(typed, refs, metadata, item_run_cu_offsets=counts) is None
        )
        # The text path writes one framed part per sampling index, also for two frames.
        video = VideoData(video.frames, self._video_metadata(1))
        ids, extra = proc.call_with_text_prompt(
            {"prompt": "<video>", "multi_modal_data": {"video": [video]}}, None
        )
        counts = extra["multimodal_item_run_cu_offsets"]
        assert counts == [0, 1]
        metadata = proc.get_mm_item_metadata(ids, extra["multimodal_data"])
        assert proc.find_mm_item_positions(ids, refs, metadata, item_run_cu_offsets=counts)

    @pytest.mark.parametrize("with_audio", [False, True])
    def test_evs_video_ends_at_the_closing_token_the_processor_wrote(self, with_audio):
        proc = _make_fast_path_audio_processor(video_target_num_patches=4)
        proc.video_pruning_rate = 0.5
        tokens = {
            proc.img_context_token: 20,
            proc.img_start_token: 500,
            proc.img_end_token: 501,
            proc._sound_context_token: 30,
            proc._sound_start: 200,
            proc._sound_end: 201,
        }

        def encode(text, **kwargs):
            ids = [tokens.get(part, 100) for part in re.findall(r"<[^>]+>|[^<]+", text)]
            return torch.tensor([ids]) if kwargs.get("return_tensors") == "pt" else ids

        proc.tokenizer.encode.side_effect = encode
        audio = self._audio_data() if with_audio else None
        video = VideoData([Image.new("RGB", (64, 64))] * 2, self._video_metadata(), audio=audio)
        media = {"multi_modal_data": {"video": [video]}}
        process = create_input_processor_with_hash(proc)
        ids, extra = process({"prompt_token_ids": [21], **media}, None)
        ordinary = extra["multimodal_input"]
        # The ordinary layout: two framed parts, the sound in the last one.
        assert ordinary.multimodal_item_run_cu_offsets == [0, 2]
        last = ordinary.multimodal_run_positions[-1] + ordinary.multimodal_run_lengths[-1]
        assert last == len(ids) and ids[-1] == (201 if with_audio else 501)
        # A framing token typed directly after the video is text: the item
        # still ends at the closing token that the processor wrote.
        for typed in ([501], [500], [201, 501]):
            typed_ids, typed_extra = process({"prompt_token_ids": [21, *typed], **media}, None)
            assert typed_ids == [*ids, *typed]
            assert typed_extra["multimodal_input"] == ordinary
        # An embedding slot after the reported end is not text.
        with pytest.raises(ValueError, match="cannot place"):
            process({"prompt_token_ids": [21, 20], **media}, None)
        # The text path reports the same end for its one framed part.
        video = VideoData(video.frames, self._video_metadata(1), audio=audio)
        media = {"multi_modal_data": {"video": [video]}}
        ids, extra = process({"prompt": "<video>", **media}, None)
        typed_ids, typed_extra = process({"prompt": "<video></img>", **media}, None)
        assert typed_ids == [*ids, 501]
        assert typed_extra["multimodal_input"] == extra["multimodal_input"]
        assert extra["multimodal_input"].multimodal_item_run_cu_offsets == [0, 1]
        # A video without a frame label wrote no part: it is not placed.
        video = VideoData(video.frames, {**video.metadata, "frames_indices": []}, audio=audio)
        with pytest.raises(ValueError, match="cannot place"):
            process({"prompt": "<video>", "multi_modal_data": {"video": [video]}}, None)


class TestNemotronEpdEvs:
    @staticmethod
    def _processor(counts: list[list[int]]) -> NemotronHMultimodalInputProcessor:
        processor = _make_fast_path_processor(
            video_context_token_id=None, video_temporal_patch_size=2
        )
        processor._config.llm_config = SimpleNamespace(vocab_size=1024, hidden_size=2)
        processor.video_pruning_rate = 0.5
        processor._video_placeholder_token_ids = [600]
        processor._add_video_prefix = False
        processor._compute_token_numbers_per_video = mock.Mock(
            side_effect=[[[sum(item), *([0] * (len(item) - 1))]] for item in counts]
        )
        processor._get_frame_separators = mock.Mock(
            side_effect=[[["frame"] * len(item)] for item in counts]
        )
        processor.tokenizer.encode.side_effect = lambda text, **kwargs: [100]
        return processor

    @pytest.mark.parametrize(
        "counts,single_video",
        [
            ([[2, 1]], True),
            ([[3, 0]], False),
            ([[2, 1, 1], [1, 2]], False),
            ([[3, 0], [1, 2]], False),
            ([[2, 1], [0, 3]], False),
        ],
    )
    @pytest.mark.parametrize("tokenized", [False, True])
    def test_handoff_rebuilds_pruned_video_layout(
        self, counts: list[list[int]], single_video: bool, tokenized: bool
    ) -> None:
        processor = self._processor(counts)
        tokens = [101] + [600] * len(counts) + [102]
        if not tokenized:
            assert isinstance(processor.tokenizer, mock.Mock)
            processor.tokenizer.encode.side_effect = lambda text, **kwargs: (
                tokens if text == "prompt" else [100]
            )
        # Odd frame counts require a padded final tubelet.
        videos = [[Image.new("RGB", (32, 32))] * (2 * len(item) - 1) for item in counts]
        inputs = {
            "multi_modal_data": {
                "video": VideoData(frames=videos[0], metadata={}) if single_video else videos
            }
        }
        inputs["prompt_token_ids" if tokenized else "prompt"] = tokens if tokenized else "prompt"
        handles = [
            {"tensor_size": [sum(item), 2], "metadata": {"retained_token_counts": item}}
            for item in counts
        ]
        prompt_token_ids, params = processor.build_disagg_prefill_multimodal_inputs(
            inputs, handles, mm_hashes=[[i] * 8 for i in range(len(handles))]
        )
        expected = [101]
        for item in counts:
            for count in item:
                expected.extend([100, 500, *([20] * count), 501])
        expected.append(102)
        assert prompt_token_ids == expected
        assert params.item_metadata is not None
        assert params.item_metadata.output_embedding_lengths == tuple(map(sum, counts))
        assert params.multimodal_input is not None
        assert params.multimodal_input.multimodal_lengths == [
            sum(item) + 2 * len(item) for item in counts
        ]
        assert params.multimodal_input.multimodal_item_run_cu_offsets == [
            sum(len(item) for item in counts[:i]) for i in range(len(counts) + 1)
        ]
        assert params.multimodal_input.multimodal_run_positions == [
            i for i, token in enumerate(expected) if token == 500
        ]
        assert params.multimodal_input.multimodal_run_lengths == [
            count + 2 for item in counts for count in item
        ]

    def test_handoff_takes_a_served_video(self, tmp_path) -> None:
        import cv2

        from tensorrt_llm.serve.chat_utils import _make_media_io

        path = tmp_path / "clip.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # pyrefly: ignore [missing-attribute]
        writer = cv2.VideoWriter(str(path), fourcc, 30, (32, 32))
        assert writer.isOpened(), "OpenCV cannot open the mp4v video writer"
        for i in range(3):
            writer.write(np.full((32, 32, 3), 40 * i, dtype=np.uint8))
        writer.release()
        # The E->P prefill worker gets the video as the trtllm-serve loader returns it.
        video = _make_media_io("video", None, None).load_bytes(path.read_bytes())
        processor = self._processor([[2, 1]])
        _, params = processor.build_disagg_prefill_multimodal_inputs(
            {"prompt_token_ids": [101, 600, 102], "multi_modal_data": {"video": [video]}},
            [{"tensor_size": [3, 2], "metadata": {"retained_token_counts": [2, 1]}}],
            mm_hashes=[[0] * 8],
        )
        assert params.multimodal_input.multimodal_run_lengths == [4, 3]

    def test_handoff_ends_the_video_at_its_closing_token(self) -> None:
        layouts = []
        # The second prompt types a closing token directly after the video.
        for tokens in ([101, 600, 102], [101, 600, 501, 102]):
            _, params = self._processor([[2, 1]]).build_disagg_prefill_multimodal_inputs(
                {
                    "prompt_token_ids": tokens,
                    "multi_modal_data": {"video": [[Image.new("RGB", (32, 32))] * 3]},
                },
                [{"tensor_size": [3, 2], "metadata": {"retained_token_counts": [2, 1]}}],
                mm_hashes=[[0] * 8],
            )
            layouts.append(params.multimodal_input)
        assert layouts[0] == layouts[1]
        assert layouts[1].multimodal_run_lengths == [4, 3]

    @pytest.mark.parametrize("item_counts", [None, [3], [-1, 4], [2, 2], [True, 2], [1.0, 2]])
    def test_handoff_rejects_invalid_retained_counts(
        self, item_counts: list[int | float] | None
    ) -> None:
        processor = self._processor([[2, 1]])
        handle = {"tensor_size": (3, 2)}
        if item_counts is not None:
            handle["metadata"] = {"retained_token_counts": item_counts}
        with pytest.raises(ValueError, match="retained_token_counts"):
            processor.build_disagg_prefill_multimodal_inputs(
                {
                    "prompt_token_ids": [600],
                    "multi_modal_data": {"video": [[Image.new("RGB", (32, 32))] * 3]},
                },
                [handle],
            )

    def test_encoder_preserves_counts_per_video_and_request(self) -> None:
        encoder = object.__new__(NemotronHMultimodalEncoder)
        torch.nn.Module.__init__(encoder)
        encoder.video_temporal_patch_size = 2
        params = [
            MultimodalParams(
                multimodal_data={
                    "video": {"video_size": [(3, 1, 32, 32), (5, 1, 32, 32)]},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        [("video", 0), ("video", 1)], output_embedding_lengths=[3, 4]
                    ),
                }
            ),
            MultimodalParams(
                multimodal_data={
                    "image": {},
                    MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                        [("image", 0)], output_embedding_lengths=[1]
                    ),
                }
            ),
        ]

        def encode(
            views: list[MultimodalParams],
        ) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
            if "image" in views[0].multimodal_data:
                return [torch.full((1, 2), 9.0)], None
            return [torch.arange(14).reshape(7, 2)], [torch.tensor([2, 1, 3, 0, 1])]

        with mock.patch.object(NemotronHVisionEncoder, "forward", side_effect=encode):
            [embeddings] = encoder.forward(params)
        assert params[0].multimodal_data["multimodal_embedding_metadata"] == [
            {"retained_token_counts": [2, 1]},
            {"retained_token_counts": [3, 0, 1]},
        ]
        assert "multimodal_embedding_metadata" not in params[1].multimodal_data
        torch.testing.assert_close(embeddings[:7], torch.arange(14).reshape(7, 2).float())
        torch.testing.assert_close(embeddings[7:], torch.full((1, 2), 9.0))

    @pytest.mark.parametrize("chunked", [False, True])
    def test_prefill_consumes_finalized_evs_layout_without_local_encoder(
        self, chunked: bool
    ) -> None:
        model = TestEvsVideoContextTokenId._make_forward_model(None)
        context = torch.tensor([1, 20, 20, 2, 20, 3])
        embeddings = torch.tensor([[1000.0, 1001.0], [2000.0, 2001.0], [3000.0, 3001.0]])
        runtime = None
        if chunked:
            runtime = MultimodalRuntimeData(
                embed_mask_cumsum=(context == 20).cumsum(0), past_seen_token_num=3, chunk_end_pos=6
            )
            context = context[3:]
        param = MultimodalParams(
            multimodal_data={"modality_type": "video", "multimodal_embedding": [embeddings]},
            multimodal_runtime=runtime,
        )
        metadata = SimpleNamespace(num_contexts=1, num_generations=1, num_ctx_tokens=len(context))
        input_ids = torch.cat([context, torch.tensor([20])])
        with mock.patch.object(
            model, "merge_evs_mm_embeds", side_effect=AssertionError("remerged")
        ):
            model.forward(
                metadata,
                input_ids=input_ids,
                multimodal_params=[param],
                mm_token_indices=torch.where(context == 20)[0],
                text_token_indices=torch.cat(
                    [torch.where(context != 20)[0], torch.tensor([len(context)])]
                ),
            )
        expected = torch.tensor(
            [
                [1.0, -1.0],
                [1000.0, 1001.0],
                [2000.0, 2001.0],
                [2.0, -2.0],
                [3000.0, 3001.0],
                [3.0, -3.0],
            ]
        )
        if chunked:
            expected = expected[3:]
        torch.testing.assert_close(
            model.llm.forward.call_args.kwargs["inputs_embeds"],
            torch.cat([expected, torch.tensor([[20.0, -20.0]])]),
        )


@pytest.mark.parametrize(
    ("video_pruning_rate", "has_vision_encoder", "slices"),
    [(0.0, True, True), (0.5, False, True), (0.5, True, False)],
    ids=["no_evs", "evs_prefill_worker", "evs_with_encoder"],
)
def test_nemotron_nano_slices_attachments_unless_evs_meets_raw_videos(
    video_pruning_rate: float, has_vision_encoder: bool, slices: bool
) -> None:
    """EVS recounts a raw video's rows only in the forward, after input
    preparation sliced any attachment batched with it by the executor's
    pre-EVS counters, so a worker that encodes videos opts out."""
    model = object.__new__(NemotronHMultimodalModel)
    torch.nn.Module.__init__(model)
    model.video_pruning_rate = video_pruning_rate
    model.vision_encoder = torch.nn.Identity() if has_vision_encoder else None

    assert model.slices_attached_embeddings is slices


class TestNemotronHMultimodalEncoderOnlyAudioValidation:
    """Encoder-only preprocessing rejects audio inputs while keeping image/video working."""

    @staticmethod
    def _make_video(with_audio: bool) -> VideoData:
        frames = [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))]
        metadata = {
            "total_num_frames": 2,
            "fps": 30.0,
            "duration": 2 / 30.0,
            "frames_indices": [0, 1],
        }
        audio = (
            AudioData(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
            if with_audio
            else None
        )
        return VideoData(frames=frames, metadata=metadata, audio=audio)

    @staticmethod
    def _stub_video_processor(proc: NemotronHMultimodalInputProcessor) -> None:
        def _fake_video_proc(images, return_tensors="pt"):
            n = len(images)
            return SimpleNamespace(
                to=lambda _dev: {
                    "pixel_values": torch.zeros((n, 3, 512, 512), dtype=torch.float32),
                    "num_patches": torch.ones(n, dtype=torch.long),
                }
            )

        setattr(proc._processor, "side_effect", _fake_video_proc)

    @staticmethod
    def _build_encoder_only_processor(
        tmp_path, *, sound_config
    ) -> NemotronHMultimodalInputProcessor:
        """Construct the processor through MultimodalEncoder._build_model."""
        from tensorrt_llm._torch.model_config import ModelConfig as TorchModelConfig
        from tensorrt_llm.llmapi import mm_encoder as mm_encoder_module
        from tensorrt_llm.llmapi.llm import BaseLLM
        from tensorrt_llm.llmapi.llm_args import MultimodalConfig, TorchLlmArgs
        from tensorrt_llm.llmapi.mm_encoder import MultimodalEncoder

        base_proc = _make_nano_processor(sound_config=sound_config)
        base_proc.config.model_type = "NemotronH_Nano_Omni_Reasoning_V3"
        base_proc.config.architectures = ["NemotronH_Nano_Omni_Reasoning_V3"]
        hf_processor = base_proc.processor
        tokenizer = base_proc.tokenizer

        encoder = object.__new__(MultimodalEncoder)
        encoder.args = TorchLlmArgs(
            model=str(tmp_path),
            gpus_per_node=1,
            trust_remote_code=True,
            mm_encoder_only=True,
            multimodal_config=MultimodalConfig(),
        )
        encoder._hf_model_dir = str(tmp_path)
        encoder._is_remote_engine_frontend = False
        encoder.mpi_session = None
        encoder._executor_cls = mock.MagicMock()

        with (
            mock.patch.object(BaseLLM, "_build_model", lambda self: None),
            mock.patch.object(MultimodalEncoder, "_try_load_tokenizer", lambda self: tokenizer),
            mock.patch.object(mm_encoder_module, "external_mpi_comm_available", lambda _: False),
            mock.patch.object(
                TorchModelConfig,
                "from_pretrained",
                return_value=SimpleNamespace(pretrained_config=base_proc.config),
            ),
            mock.patch(
                "tensorrt_llm._torch.models.modeling_nemotron_h_multimodal.transformers"
                ".AutoImageProcessor.from_pretrained",
                return_value=hf_processor,
            ),
        ):
            encoder._build_model()

        proc = encoder.input_processor
        assert isinstance(proc, NemotronHMultimodalInputProcessor)
        proc._img_start_token_ids = [500]
        proc._img_end_token_ids = [501]
        proc.image_start_token_id = 500
        proc.image_end_token_id = 501
        if sound_config is None:
            proc._sound_context_token_id = None
        return proc

    def test_supported_modalities_excludes_audio_in_encoder_only_mode(self, tmp_path) -> None:
        full_proc = _make_audio_processor()
        full_proc.config.model_type = "NemotronH_Nano_Omni_Reasoning_V3"
        enc_proc = self._build_encoder_only_processor(
            tmp_path, sound_config=_make_extractor_config()
        )

        assert "audio" in full_proc.supported_modalities
        assert enc_proc.supported_modalities == frozenset({"image", "video"})

    def test_encoder_only_rejects_standalone_and_video_extracted_audio(self, tmp_path) -> None:
        proc = self._build_encoder_only_processor(tmp_path, sound_config=_make_extractor_config())
        proc._add_video_prefix = False
        self._stub_video_processor(proc)

        # Video with extracted audio (text prompt and tokenized fast path).
        with pytest.raises(ValueError, match="does not yet encode audio extracted from video"):
            proc(
                {"prompt": "<video>", "multi_modal_data": {"video": [self._make_video(True)]}},
                None,
            )
        with pytest.raises(ValueError, match="does not yet encode audio extracted from video"):
            proc(
                {
                    "prompt_token_ids": [1, proc.video_context_token_id, 2],
                    "multi_modal_data": {"video": [self._make_video(True)]},
                },
                None,
            )
        # Multi-video where only the second clip carries audio.
        with pytest.raises(ValueError, match="does not yet encode audio extracted from video"):
            proc(
                {
                    "prompt": "<video><video>",
                    "multi_modal_data": {
                        "video": [self._make_video(False), self._make_video(True)]
                    },
                },
                None,
            )
        # Standalone audio (text prompt, tokenized fast path, and mixed image + audio).
        audio_item = (np.zeros(16000, dtype=np.float32), 16000)
        with pytest.raises(ValueError, match="currently supports image/video inputs, not audio"):
            proc(
                {"prompt": AUDIO_PLACEHOLDER, "multi_modal_data": {"audio": [audio_item]}},
                None,
            )
        with pytest.raises(ValueError, match="currently supports image/video inputs, not audio"):
            proc(
                {
                    "prompt_token_ids": [1, 30, 2],
                    "multi_modal_data": {"audio": [audio_item]},
                },
                None,
            )
        with pytest.raises(ValueError, match="currently supports image/video inputs, not audio"):
            proc(
                {
                    "prompt": f"<image>{AUDIO_PLACEHOLDER}",
                    "multi_modal_data": {
                        "image": [Image.new("RGB", (64, 64))],
                        "audio": [audio_item],
                    },
                },
                None,
            )

        # Legal control: video without audio still succeeds in encoder-only mode.
        token_ids, extra = proc(
            {"prompt": "<video>", "multi_modal_data": {"video": [self._make_video(False)]}},
            None,
        )
        assert token_ids
        assert "video" in extra["multimodal_data"]
        assert "audio" not in extra["multimodal_data"]["video"]

    def test_full_model_still_accepts_video_extracted_audio_and_standalone_audio(self) -> None:
        proc = _make_audio_processor()
        proc._add_video_prefix = False
        self._stub_video_processor(proc)

        _, video_extra = proc(
            {"prompt": "<video>", "multi_modal_data": {"video": [self._make_video(True)]}},
            None,
        )
        assert "audio" in video_extra["multimodal_data"]["video"]

        audio_item = (np.zeros(16000, dtype=np.float32), 16000)
        _, audio_extra = proc(
            {"prompt": AUDIO_PLACEHOLDER, "multi_modal_data": {"audio": [audio_item]}},
            None,
        )
        assert "audio" in audio_extra["multimodal_data"]

    def test_encoder_only_without_sound_config_still_encodes_video_with_audio_track(
        self, tmp_path
    ) -> None:
        proc = self._build_encoder_only_processor(tmp_path, sound_config=None)
        proc._add_video_prefix = False
        self._stub_video_processor(proc)

        token_ids, extra = proc(
            {"prompt": "<video>", "multi_modal_data": {"video": [self._make_video(True)]}},
            None,
        )
        assert token_ids
        assert "video" in extra["multimodal_data"]
        assert "audio" not in extra["multimodal_data"]["video"]


@pytest.mark.parametrize(
    "ids,refs,lengths,starts",
    [
        # <image><so_embedding>
        ([19, 18, 18, 18, 20, 28, 27, 27, 29], [("image", 0), ("audio", 0)], [3, 2], [0, 5]),
        # <image><image><so_embedding>
        (
            [19, 18, 20, 19, 18, 18, 20, 28, 27, 29],
            [("image", 0), ("image", 1), ("audio", 0)],
            [1, 2, 1],
            [0, 3, 7],
        ),
        # A video that ends with its audio stream, then an image.
        ([19, 18, 20, 28, 27, 29, 19, 18, 18, 20], [("video", 0), ("image", 0)], [2, 2], [0, 6]),
        # <so_embedding><image>
        ([28, 27, 29, 19, 18, 20], [("audio", 0), ("image", 0)], [1, 1], [0, 3]),
        # <video><image> on a checkpoint without sound tokens.
        ([19, 18, 20, 19, 18, 18, 20], [("video", 0), ("image", 0)], [1, 2], [0, 3]),
    ],
)
def test_touching_items_are_cut_by_the_declared_framing(ids, refs, lengths, starts):
    processor = object.__new__(NemotronHMultimodalInputProcessor)
    processor._config = SimpleNamespace(llm_config=SimpleNamespace(vocab_size=1000))
    processor.img_context_token_id = 18
    processor._img_start_token_ids, processor._img_end_token_ids = [19], [20]
    sound = (27, 28, 29) if 27 in ids else (None, None, None)
    processor._sound_context_token_id = sound[0]
    processor._sound_start_token_id, processor._sound_end_token_id = sound[1:]
    processor.video_pruning_rate = 0.0
    metadata = MultimodalItemMetadata(refs, output_embedding_lengths=lengths)

    placed = processor.find_mm_item_positions(ids, refs, metadata)
    assert placed is not None
    assert placed[1].multimodal_positions == starts
    assert placed[1].multimodal_lengths == [b - a for a, b in zip(starts, [*starts[1:], len(ids)])]
    # A closing token typed between the two items belongs to neither and stays text.
    cut = starts[1]
    typed = processor.find_mm_item_positions([*ids[:cut], 20, *ids[cut:]], refs, metadata)
    assert typed[1].multimodal_positions == [starts[0], *(start + 1 for start in starts[1:])]
    assert typed[1].multimodal_lengths == placed[1].multimodal_lengths


@pytest.mark.parametrize(
    "ids,refs,lengths,runs",
    [
        # <img> typed directly before and after one image, </img> apart from it.
        ([19, 19, 18, 18, 20, 19, 5, 20], [("image", 0)], [2], [[(1, 4)]]),
        # </img> typed before two touching images, <img> apart between two images.
        (
            [20, 19, 18, 20, 19, 18, 18, 20],
            [("image", 0), ("image", 1)],
            [1, 2],
            [[(1, 3)], [(4, 4)]],
        ),
        (
            [19, 18, 20, 5, 19, 5, 19, 18, 20],
            [("image", 0), ("image", 1)],
            [1, 1],
            [[(0, 3)], [(6, 3)]],
        ),
        # <img> typed before and <so_end> after touching items of two modalities.
        (
            [19, 19, 18, 20, 28, 27, 29, 29],
            [("image", 0), ("audio", 0)],
            [1, 1],
            [[(1, 3)], [(4, 3)]],
        ),
        # <img> typed before the frame label (5) of a video that touches an image.
        (
            [19, 5, 19, 18, 18, 20, 19, 18, 20],
            [("video", 0), ("image", 0)],
            [2, 1],
            [[(2, 4)], [(6, 3)]],
        ),
        # </img> typed after a video of two frames.
        ([5, 19, 18, 20, 5, 19, 18, 20, 20], [("video", 0)], [2], [[(1, 3), (5, 3)]]),
    ],
)
def test_typed_framing_token_stays_out_of_the_item(ids, refs, lengths, runs):
    processor = object.__new__(NemotronHMultimodalInputProcessor)
    processor._config = SimpleNamespace(llm_config=SimpleNamespace(vocab_size=1000))
    processor.img_context_token_id = 18
    processor._img_start_token_ids, processor._img_end_token_ids = [19], [20]
    processor._sound_context_token_id = 27
    processor._sound_start_token_id, processor._sound_end_token_id = 28, 29
    processor.video_pruning_rate = 0.0
    metadata = MultimodalItemMetadata(refs, output_embedding_lengths=lengths)

    spans = processor.find_mm_item_positions(ids, refs, metadata)[1]
    flat = list(zip(spans.multimodal_run_positions, spans.multimodal_run_lengths))
    bounds = spans.multimodal_item_run_cu_offsets
    # Each item owns its own (start, length) runs; a typed token is in none of them.
    assert [flat[a:b] for a, b in zip(bounds, bounds[1:])] == runs
    # The offsets of the framing tokens count within the item runs.
    owned = [p for start, size in flat for p in range(start, start + size)]
    assert spans.special_token_offsets == [n for n, p in enumerate(owned) if ids[p] not in (18, 27)]


def test_tokenized_image_and_video_preserve_prompt_order():
    model_path = get_checkpoint("NVIDIA-Nemotron-Nano-12B-v2-VL-BF16")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    assert tokenizer is not None
    processor = create_input_processor(model_path, tokenizer=tokenizer)
    assert isinstance(processor, NemotronHMultimodalInputProcessor)
    process = create_input_processor_with_hash(processor)
    # The text before the video ends in a line break, which does not merge with
    # the video's first word, so the text and the token request expand alike.
    prompt = "First\n<video> then <image>."
    frame = Image.new("RGB", (64, 64))
    inputs = {
        "multi_modal_data": {
            "image": [frame],
            "video": [VideoData([frame], {"fps": 1.0, "frames_indices": [0]})],
        },
    }
    order = [{"modality": "video", "index": 0}, {"modality": "image", "index": 0}]
    ids, extra = process({"prompt": prompt, "mm_item_order": order, **inputs}, None)
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    expanded, token_extra = process({"prompt_token_ids": tokens, **inputs}, None)
    assert expanded == ids
    identity = token_extra["multimodal_input"]
    assert identity == extra["multimodal_input"]
    assert len(identity.multimodal_hashes) == 2
    assert identity.multimodal_hashes[0] != identity.multimodal_hashes[1]
    # The digests follow the prompt, not the order of the media mapping.
    media = dict(reversed(inputs["multi_modal_data"].items()))
    reordered = process({"prompt_token_ids": tokens, "multi_modal_data": media}, None)[1]
    assert reordered["multimodal_input"] == identity
    # The markers give the order. An image-first item order, as a chat with a
    # video turn before an image turn produces, is rejected, and a request
    # without one is placed by its markers.
    for request in ({"prompt_token_ids": tokens}, {"prompt": prompt}):
        with pytest.raises(ValueError, match="prompt item order"):
            process({**request, "mm_item_order": order[::-1], **inputs}, None)
    _, plain = process({"prompt": prompt, **inputs}, None)
    assert plain["multimodal_input"] == identity
    metadata = plain["multimodal_data"][MULTIMODAL_ENCODER_ITEM_METADATA_KEY]
    assert metadata.item_refs == (("video", 0), ("image", 0))
    # A caller's IDs stay as supplied around both items: "a" and "b" encode to
    # two IDs, and their text "ab" to another one.
    apart = [i for piece in "ab" for i in tokenizer.encode(piece, add_special_tokens=False)]
    assert apart != tokenizer.encode("ab", add_special_tokens=False)
    video_id, image_id = tokenizer.convert_tokens_to_ids(["<video>", "<image>"])
    pieces = [*apart, video_id, *apart, image_id, *apart]
    kept, kept_extra = process({"prompt_token_ids": pieces, **inputs}, None)
    spans = kept_extra["multimodal_input"]
    (video, image), (video_size, image_size) = spans.multimodal_positions, spans.multimodal_lengths
    assert kept[: len(apart)] == apart
    assert kept[video + video_size : image] == apart
    assert kept[image + image_size :] == apart
    # A tokenizer that splits the video marker cannot keep the IDs next to it.
    processor._video_placeholder_token_ids = [1060, 24073, 1062]
    with pytest.raises(ValueError, match="not one token"):
        process({"prompt_token_ids": tokens, **inputs}, None)
    # A modality without items is not in the request: this one has an image.
    image_only = {"multi_modal_data": {"image": [frame], "video": []}}
    kept, _ = process({"prompt_token_ids": [*apart, image_id, *apart], **image_only}, None)
    assert kept[: len(apart)] == kept[-len(apart) :] == apart
    # EVS cannot prune a mixed request, so it is rejected first, before encoding.
    processor.video_pruning_rate = 0.5
    for request in ({"prompt": prompt, "mm_item_order": order}, {"prompt_token_ids": tokens}):
        with pytest.raises(ValueError, match="EVS video pruning"):
            process({**request, **inputs}, None)


class TestVisionFinalLayerNorm:
    """Tests for loading and applying optional vision_final_layernorm weights."""

    @staticmethod
    def _build_vision_encoder(
        *,
        monkeypatch: pytest.MonkeyPatch,
        vit_hidden_size: int = 8,
        projector_hidden_size: int = 16,
        llm_hidden_size: int = 12,
        patch_size: int = 16,
        dtype: torch.dtype = torch.float32,
        layer_norm_eps: float | None = 1e-5,
    ) -> NemotronHVisionEncoder:
        vision_cfg_kwargs = {"video_temporal_patch_size": 2}
        if layer_norm_eps is not None:
            vision_cfg_kwargs["layer_norm_eps"] = layer_norm_eps
        vision_cfg = transformers.PretrainedConfig(**vision_cfg_kwargs)
        llm_cfg = transformers.PretrainedConfig(hidden_size=llm_hidden_size, rms_norm_eps=1e-6)
        cfg = transformers.PretrainedConfig(
            force_image_size=64,
            patch_size=patch_size,
            downsample_ratio=0.5,
            ps_version="v2",
            vit_hidden_size=vit_hidden_size,
            projector_hidden_size=projector_hidden_size,
            torch_dtype=dtype,
            llm_config=llm_cfg,
            vision_config=vision_cfg,
        )
        model_cfg = SimpleNamespace(
            pretrained_config=cfg,
            video_pruning_rate=0.0,
            multimodal_config=None,
            get_encoder_attention_backend=lambda *args, **kwargs: "VANILLA",
        )

        class _StubVisionModel(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.loaded_weights = None
                self.next_output = None
                self.last_num_frames = None

            def load_weights(self, weights):
                self.loaded_weights = weights

            def forward(self, x, image_sizes=None, num_frames=None):
                self.last_num_frames = num_frames
                return self.next_output

        mod = importlib.import_module(NemotronHVisionEncoder.__module__)
        monkeypatch.setattr(mod, "RADIOVisionModel", _StubVisionModel)
        encoder = NemotronHVisionEncoder(model_cfg).eval()
        return encoder

    @staticmethod
    def _modelopt_weights(
        encoder: NemotronHVisionEncoder,
        *,
        ln_weight: torch.Tensor | None = None,
        ln_bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        weights = {
            "vision_projector.mlp1.norm.weight": encoder.mlp1[0].weight.detach().clone(),
            "vision_projector.mlp1.linear1.weight": encoder.mlp1[1].weight.detach().clone(),
            "vision_projector.mlp1.linear2.weight": encoder.mlp1[3].weight.detach().clone(),
            "vision_model.embeddings.patch_projection.weight": torch.zeros(1),
        }
        if ln_weight is not None:
            weights["vision_projector.vision_final_layernorm.weight"] = ln_weight
        if ln_bias is not None:
            weights["vision_projector.vision_final_layernorm.bias"] = ln_bias
        return weights

    def test_normalize_vision_weights_modelopt_renames_and_rejects_unknown_suffix(self) -> None:
        w = torch.linspace(0.9, 1.1, 8)
        b = torch.linspace(-0.1, 0.1, 8)
        weights = {
            "vision_projector.mlp1.norm.weight": torch.ones(32),
            "vision_projector.vision_final_layernorm.weight": w,
            "vision_projector.vision_final_layernorm.bias": b,
        }
        remapped = _normalize_vision_weights(weights)
        assert remapped["vision_final_layernorm.weight"] is w
        assert remapped["vision_final_layernorm.bias"] is b
        assert "vision_projector.vision_final_layernorm.weight" not in remapped

        bad_weights = {
            "vision_projector.mlp1.norm.weight": torch.ones(32),
            "vision_projector.vision_final_layernorm.input_scale": torch.tensor(1.0),
        }
        with pytest.raises(ValueError, match="Unrecognized vision weight"):
            _normalize_vision_weights(bad_weights)

    def test_normalize_vision_weights_release_format_preserves_optional_layernorm(self) -> None:
        w = torch.ones(8)
        b = torch.zeros(8)
        with_ln = {
            "mlp1.0.weight": torch.ones(32),
            "vision_final_layernorm.weight": w,
            "vision_final_layernorm.bias": b,
            "language_model.foo": torch.zeros(1),
        }
        out = _normalize_vision_weights(with_ln)
        assert out["vision_final_layernorm.weight"] is w
        assert out["vision_final_layernorm.bias"] is b
        assert "language_model.foo" not in out

        without_ln = {"mlp1.0.weight": torch.ones(32)}
        assert "vision_final_layernorm.weight" not in _normalize_vision_weights(without_ln)

    @pytest.mark.parametrize("configured_eps,expected_eps", [(1e-5, 1e-5), (None, 1e-6)])
    def test_load_weights_handles_present_absent_and_reload(
        self,
        monkeypatch: pytest.MonkeyPatch,
        configured_eps: float | None,
        expected_eps: float,
    ) -> None:
        encoder = self._build_vision_encoder(
            monkeypatch=monkeypatch, dtype=torch.bfloat16, layer_norm_eps=configured_eps
        )
        assert encoder.vision_final_layernorm is None

        ln_w = torch.linspace(0.95, 1.05, 8, dtype=torch.bfloat16)
        ln_b = torch.linspace(-0.05, 0.05, 8, dtype=torch.bfloat16)
        encoder.load_weights(self._modelopt_weights(encoder, ln_weight=ln_w, ln_bias=ln_b))

        ln = encoder.vision_final_layernorm
        assert isinstance(ln, torch.nn.LayerNorm)
        assert ln.eps == expected_eps
        assert ln.weight.dtype == encoder.mlp1[0].weight.dtype
        assert ln.weight.device == encoder.mlp1[0].weight.device
        assert not ln.training
        assert torch.equal(ln.weight, ln_w)
        assert torch.equal(ln.bias, ln_b)

        encoder.load_weights(self._modelopt_weights(encoder))
        assert encoder.vision_final_layernorm is None

    @pytest.mark.parametrize("missing", ["bias", "weight"])
    def test_load_weights_rejects_partial_vision_final_layernorm(
        self, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        encoder = self._build_vision_encoder(monkeypatch=monkeypatch)
        weights = self._modelopt_weights(
            encoder,
            ln_weight=None if missing == "weight" else torch.ones(8),
            ln_bias=None if missing == "bias" else torch.zeros(8),
        )
        with pytest.raises(RuntimeError):
            encoder.load_weights(weights)

    def test_extract_feature_and_dynamic_apply_vision_final_layernorm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        generator = torch.Generator().manual_seed(0)
        encoder = self._build_vision_encoder(monkeypatch=monkeypatch, layer_norm_eps=1e-6)
        ln_w = torch.linspace(0.9, 1.1, 8)
        ln_b = torch.linspace(-0.2, 0.2, 8)

        raw_vit = torch.randn(2, 16, 8, generator=generator) * 45.0 + 3.0
        pixel_values = torch.zeros(2, 3, 64, 64)
        pixel_values_flat = torch.zeros(1, 32, 768)
        image_sizes = [(64, 64), (64, 64)]

        # Without vision_final_layernorm: matches un-normalized shuffle + mlp1.
        encoder.load_weights(self._modelopt_weights(encoder))
        encoder.vision_model.next_output = raw_vit
        out_static_unnorm = encoder.extract_feature(pixel_values)
        ref_static_unnorm = encoder.mlp1(
            encoder.pixel_shuffle(raw_vit.reshape(2, 4, 4, 8), scale_factor=0.5).reshape(2, 4, 32)
        )
        assert torch.allclose(out_static_unnorm, ref_static_unnorm, rtol=1e-5, atol=1e-5)

        encoder.vision_model.next_output = raw_vit.reshape(1, 32, 8)
        out_dyn_unnorm = encoder.extract_feature_dynamic(pixel_values_flat, image_sizes)
        ref_dyn_unnorm = encoder.mlp1(
            encoder.pixel_shuffle_dynamic_res(raw_vit.reshape(1, 32, 8), image_sizes)
        )
        assert torch.allclose(out_dyn_unnorm, ref_dyn_unnorm, rtol=1e-5, atol=1e-5)

        # With vision_final_layernorm: matches LayerNorm before shuffle + mlp1 on image,
        # video (num_frames), and dynamic paths, and diverges from un-normalized output.
        encoder.load_weights(self._modelopt_weights(encoder, ln_weight=ln_w, ln_bias=ln_b))
        normed = F.layer_norm(raw_vit, (8,), ln_w, ln_b, eps=1e-6)
        ref_static_norm = encoder.mlp1(
            encoder.pixel_shuffle(normed.reshape(2, 4, 4, 8), scale_factor=0.5).reshape(2, 4, 32)
        )
        encoder.vision_model.next_output = raw_vit
        out_static_norm = encoder.extract_feature(pixel_values)
        assert torch.allclose(out_static_norm, ref_static_norm, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out_static_norm, out_static_unnorm, rtol=1e-2, atol=1e-2)

        out_video_norm = encoder.extract_feature(pixel_values, num_frames=2)
        assert encoder.vision_model.last_num_frames == 2
        assert torch.allclose(out_video_norm, ref_static_norm, rtol=1e-5, atol=1e-5)

        encoder.vision_model.next_output = raw_vit.reshape(1, 32, 8)
        out_dyn_norm = encoder.extract_feature_dynamic(pixel_values_flat, image_sizes)
        ref_dyn_norm = encoder.mlp1(
            encoder.pixel_shuffle_dynamic_res(normed.reshape(1, 32, 8), image_sizes)
        )
        assert torch.allclose(out_dyn_norm, ref_dyn_norm, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out_dyn_norm, out_dyn_unnorm, rtol=1e-2, atol=1e-2)
