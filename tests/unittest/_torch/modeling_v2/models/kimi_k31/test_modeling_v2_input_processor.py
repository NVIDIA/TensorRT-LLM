# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Kimi K3.1 image inputs, request admission and prompt tokenization.

The processor tests stub the HF image processor's ``media_proc_cfg``, so all but one test run without a checkpoint.
That one runs the real processor through the LLM API's hashing wrapper when ``LLM_MODELS_ROOT`` holds the Kimi-K3
checkpoint (K3.1's image input is K3's).
"""

from __future__ import annotations

import math
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import (
    K31InputProcessor,
    _navit_max_patches,
    moonvit_max_image_grid,
)
from tensorrt_llm._torch.models import modeling_kimi_k3_vl
from tensorrt_llm.inputs.multimodal import MultimodalParams

#: K3.1's checkpoint processor limits (``preprocessor_config.json`` ``media_proc_cfg``).
K31_MEDIA = {
    "in_patch_limit": 65536,
    "patch_size": 14,
    "merge_kernel_size": 2,
    "patch_limit_on_one_side": 512,
}


pytestmark = pytest.mark.cpu_only

_PATCH = 14


def _media_proc_cfg(in_patch_limit=65536):
    """K3.1's checkpoint processor limits, with ``in_patch_limit``."""
    return {**K31_MEDIA, "in_patch_limit": in_patch_limit}


def _processor(*, in_patch_limit=65536):
    """An input processor around a stub HF image processor."""
    processor = K31InputProcessor.__new__(K31InputProcessor)
    processor._media_placeholder_token_id = 163605
    processor._config = SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=_PATCH, merge_kernel_size=(2, 2))
    )
    processor._processor = SimpleNamespace(
        image_processor=SimpleNamespace(media_proc_cfg=_media_proc_cfg(in_patch_limit))
    )
    processor._dtype = torch.bfloat16
    return processor


def _navit_patches(width, height, *, in_patch_limit, side=512, merge=2):
    """Patches of the grid the HF ``navit_resize_image`` gives an image."""
    s1 = math.sqrt(in_patch_limit / (max(1.0, width // _PATCH) * max(1.0, height // _PATCH)))
    scale = min(1.0, s1, side * _PATCH / width, side * _PATCH / height)
    new_w = min(max(1, int(width * scale)), side * _PATCH)
    new_h = min(max(1, int(height * scale)), side * _PATCH)
    factor = merge * _PATCH
    return merge * math.ceil(new_h / factor) * merge * math.ceil(new_w / factor)


def _payload(*grids, pixel_rows=None):
    """Packed MoonViT media whose pixel rows count up."""
    if pixel_rows is None:
        pixel_rows = sum(t * h * w for t, h, w in grids)
    return {
        "pixel_values": torch.arange(pixel_rows, dtype=torch.float32)
        .view(-1, 1, 1, 1)
        .expand(-1, 3, _PATCH, _PATCH),
        "image_grid_thw": torch.tensor(grids, dtype=torch.int64),
    }


# ---------------------------------------------------------------------------
# Processor geometry
# ---------------------------------------------------------------------------


def test_max_image_bounds_resized_images():
    bound = _navit_max_patches(_PATCH, 2, 65536, 512)
    sizes = list(range(1, 400, 7)) + list(range(400, 30000, 97))

    assert max(_navit_patches(w, h, in_patch_limit=65536) for w in sizes for h in sizes) <= bound


def test_largest_image_grid_holds_the_most_patches_the_processor_produces():
    """The vision tower's attention capacity and KV-capacity profiling image."""
    t, h, w = moonvit_max_image_grid(_media_proc_cfg(65536), (2, 2), _PATCH)

    assert (t, h, w) == (1, 220, 306)
    assert t * h * w == _navit_max_patches(_PATCH, 2, 65536, 512)
    assert h % 2 == w % 2 == 0 and max(h, w) <= 512


# ---------------------------------------------------------------------------
# Item metadata
# ---------------------------------------------------------------------------


def test_item_metadata_for_one_and_two_images():
    processor = _processor()

    one = processor.get_mm_item_metadata([], {"image": _payload((1, 400, 128))})
    assert one.item_refs == (("image", 0),)
    assert one.encoder_token_lengths == (51200,)
    assert one.output_embedding_lengths == (12800,)

    two = processor.get_mm_item_metadata([], {"image": _payload((1, 400, 128), (1, 72, 102))})
    two.validate()
    assert two.item_refs == (("image", 0), ("image", 1))
    assert two.encoder_token_lengths == (51200, 7344)
    assert two.output_embedding_lengths == (12800, 1836)


def test_item_metadata_rejects_a_grid_outside_the_processor_geometry():
    with pytest.raises(ValueError, match="outside the processor geometry"):
        _processor().get_mm_item_metadata([], {"image": _payload((1, 514, 2))})


# ---------------------------------------------------------------------------
# Prompt processing
# ---------------------------------------------------------------------------


def test_prompts_with_other_modalities_are_refused():
    with pytest.raises(ValueError, match="image inputs only"):
        _processor().call_with_text_prompt(
            {
                "prompt": "Describe it.",
                "multi_modal_data": {"video": [Image.new("RGB", (28, 28))]},
            },
            None,
        )


@pytest.mark.parametrize(
    "target",
    [
        "kimi_k31_pro_mxfp4__sm_103__tep",
        "kimi_k31_pro_mxfp4__sm_103__dep",
        "kimi_k31_pro_mxfp4__sm_10x__default",
    ],
)
def test_generation_only_image_request_needs_no_local_tower(target: str) -> None:
    modeling = import_module(f"tensorrt_llm._torch.modeling_v2.models.kimi_k31.{target}.modeling")
    image = MultimodalParams(multimodal_data={"image": _payload((1, 2, 2))})
    request = SimpleNamespace(
        py_multimodal_data=image.multimodal_data, is_generation_only_request=True
    )

    modeling.validate_image_request(None, request)
    assert modeling.image_embeddings(None, [image], num_contexts=0) == []

    request.is_generation_only_request = False
    with pytest.raises(ValueError, match="no vision tower"):
        modeling.validate_image_request(None, request)


# ---------------------------------------------------------------------------
# The real processor through the LLM API's hashing wrapper
# ---------------------------------------------------------------------------

_MODELS_ROOT = llm_models_root()
_KIMI_K3_DIR = None if _MODELS_ROOT is None else _MODELS_ROOT / "Kimi-K3"
_NEEDS_K3 = pytest.mark.skipif(
    _KIMI_K3_DIR is None or not _KIMI_K3_DIR.is_dir(), reason="needs the Kimi-K3 checkpoint"
)


def _process(processor_cls, prompt, multi_modal_data):
    """Run ``processor_cls`` on the checkpoint the way the LLM API does, with multimodal hashing."""
    from transformers import AutoTokenizer

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.inputs import create_input_processor_with_hash
    from tensorrt_llm.sampling_params import SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(str(_KIMI_K3_DIR), trust_remote_code=True)
    config = ModelConfig.from_pretrained(
        str(_KIMI_K3_DIR), trust_remote_code=True
    ).pretrained_config
    processor = processor_cls(str(_KIMI_K3_DIR), config, tokenizer, trust_remote_code=True)
    token_ids, extra = create_input_processor_with_hash(processor)(
        {"prompt": prompt, "multi_modal_data": multi_modal_data}, SamplingParams()
    )
    # Hashing falls back silently on an error, so require its output.
    assert extra.get("multimodal_input") is not None
    return processor, token_ids, extra


@_NEEDS_K3
def test_processor_matches_the_engine_k3_processor_on_a_fixed_image():
    """Token ids, pixels, grids and multimodal positions of one fixed image: the family's processor gives the
    engine K3 processor's."""
    image = Image.new("RGB", (448, 336))
    image.putdata(
        [
            ((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
            for y in range(336)
            for x in range(448)
        ]
    )
    prompt = "<|kimi_image_placeholder|>Describe the image."
    _, ours, our_extra = _process(K31InputProcessor, prompt, {"image": [image]})
    _, engine, engine_extra = _process(
        modeling_kimi_k3_vl.KimiK3InputProcessor, prompt, {"image": [image]}
    )

    assert ours == engine
    assert ours.count(163605) > 0
    for key in ("pixel_values", "image_grid_thw"):
        assert torch.equal(
            our_extra["multimodal_data"]["image"][key],
            engine_extra["multimodal_data"]["image"][key],
        )
    our_input, engine_input = our_extra["multimodal_input"], engine_extra["multimodal_input"]
    assert our_input.multimodal_positions == engine_input.multimodal_positions
    assert our_input.multimodal_lengths == engine_input.multimodal_lengths


@pytest.mark.parametrize("size", [17, 256])
def test_text_prompt_truncates_encoded_ids(size):
    processor = _processor()
    ids = list(range(size))
    processor._encode_prompt = lambda text: ids
    result, extra = processor.call_with_text_prompt(
        {"prompt": "example"}, SimpleNamespace(truncate_prompt_tokens=128)
    )
    assert result == ids[-128:]
    assert extra == {}


def test_media_token_without_image_is_rejected():
    processor = _processor()
    processor._encode_prompt = lambda _: [processor._media_placeholder_token_id]
    with pytest.raises(ValueError, match="requires a corresponding image"):
        processor.call_with_text_prompt({"prompt": "<|media_pad|>"}, None)


# ---------------------------------------------------------------------------
# Tokenized prompt <|media_pad|> and <|kimi_image_placeholder|> expansion
# ---------------------------------------------------------------------------

_BOS_ID = 163584
_SEP_ID = 163588
_MEDIA_BEGIN_ID = 163602
_MEDIA_CONTENT_ID = 163603
_MEDIA_END_ID = 163604
_MEDIA_PAD_ID = 163605
_KIMI_NATIVE_PLACEHOLDER_IDS = [27, 91, 74, 30223, 11947, 114136, 91, 29]


class _FakeKimiTokenizer:
    """Minimal deterministic tokenizer matching Kimi K3 / K3.1 special and BPE tokens."""

    def __init__(self, *, include_sep: bool = True, add_bos: bool = True) -> None:
        self._add_bos = add_bos
        self._added: dict[str, int] = {
            "<|media_begin|>": _MEDIA_BEGIN_ID,
            "<|media_content|>": _MEDIA_CONTENT_ID,
            "<|media_end|>": _MEDIA_END_ID,
            "<|media_pad|>": _MEDIA_PAD_ID,
        }
        if include_sep:
            self._added["<|sep|>"] = _SEP_ID
        if add_bos:
            self._added["<|begin_of_text|>"] = _BOS_ID
        self.all_special_tokens = list(self._added)

    def get_added_vocab(self) -> dict[str, int]:
        return dict(self._added)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [_BOS_ID] if (add_special_tokens and self._add_bos) else []
        idx = 0
        ordered_added = sorted(self._added, key=len, reverse=True)
        while idx < len(text):
            if text.startswith("<|kimi_image_placeholder|>", idx):
                ids.extend(_KIMI_NATIVE_PLACEHOLDER_IDS)
                idx += len("<|kimi_image_placeholder|>")
                continue
            matched = None
            for token_str in ordered_added:
                if text.startswith(token_str, idx):
                    matched = token_str
                    break
            if matched is not None:
                ids.append(self._added[matched])
                idx += len(matched)
            else:
                ids.append(1000 + ord(text[idx]))
                idx += 1
        return ids

    def __call__(
        self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None
    ):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)


class _FakeKimiHFProcessor:
    """Stub HF ``KimiK3Processor`` emitting ``<|media_begin|>image WxH<|media_content|><|media_pad|><|media_end|>``."""

    def __init__(self, tokenizer: _FakeKimiTokenizer, *, in_patch_limit: int = 65536) -> None:
        self.tokenizer = tokenizer
        self.image_processor = SimpleNamespace(media_proc_cfg=_media_proc_cfg(in_patch_limit))

    def __call__(self, *, medias, text: str, return_tensors: str = "pt"):
        updated = text
        grids = []
        for media in medias:
            img = media["image"]
            w, h = img.size
            grid_h = max(2, (h // _PATCH + 1) // 2 * 2)
            grid_w = max(2, (w // _PATCH + 1) // 2 * 2)
            grids.append((1, grid_h, grid_w))
            block = f"<|media_begin|>image {w}x{h}<|media_content|><|media_pad|><|media_end|>"
            updated = updated.replace("<|kimi_image_placeholder|>", block, 1)
        encoded = self.tokenizer.encode(updated, add_special_tokens=True)
        total_patches = sum(t * gh * gw for t, gh, gw in grids)
        return {
            "input_ids": torch.tensor([encoded], dtype=torch.long),
            "pixel_values": torch.arange(total_patches, dtype=torch.float32)
            .view(-1, 1, 1, 1)
            .expand(-1, 3, _PATCH, _PATCH),
            "grid_thws": torch.tensor(grids, dtype=torch.int64),
        }


def _fake_kimi_processor(
    processor_cls,
    *,
    include_sep: bool = True,
    add_bos: bool = True,
):
    tokenizer = _FakeKimiTokenizer(include_sep=include_sep, add_bos=add_bos)
    hf_processor = _FakeKimiHFProcessor(tokenizer)
    proc = processor_cls.__new__(processor_cls)
    proc._config = SimpleNamespace(
        model_type="kimi_k31" if processor_cls is K31InputProcessor else "kimi_k3",
        vocab_size=163840,
        media_placeholder_token_id=_MEDIA_PAD_ID,
        image_placeholder="<|kimi_image_placeholder|>",
        vision_config=SimpleNamespace(patch_size=_PATCH, merge_kernel_size=(2, 2)),
    )
    proc._tokenizer = tokenizer
    proc._processor = hf_processor
    proc._dtype = torch.bfloat16
    proc._media_placeholder_token_id = _MEDIA_PAD_ID
    proc._multimodal_hashing_supported = None
    if processor_cls is K31InputProcessor:
        proc._encode_prompt = lambda text: tokenizer.encode(text, add_special_tokens=True)
    return proc, tokenizer


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
def test_tokenized_media_pad_matches_text_prompt_and_hashing(processor_cls):
    from tensorrt_llm.inputs import create_input_processor_with_hash
    from tensorrt_llm.sampling_params import SamplingParams

    proc, tokenizer = _fake_kimi_processor(processor_cls)
    wrapped = create_input_processor_with_hash(proc)
    image = Image.new("RGB", (56, 28), color=(10, 20, 30))

    text_ids, text_extra = wrapped(
        {"prompt": "<|kimi_image_placeholder|>Describe.", "multi_modal_data": {"image": [image]}},
        SamplingParams(),
    )
    pad_prompt_ids = tokenizer.encode("<|media_pad|>Describe.", add_special_tokens=True)
    pad_ids, pad_extra = wrapped(
        {"prompt_token_ids": pad_prompt_ids, "multi_modal_data": {"image": [image]}},
        SamplingParams(),
    )

    assert pad_ids == text_ids
    assert pad_ids.count(_MEDIA_PAD_ID) == proc.get_num_tokens_per_image(image=image)
    assert _MEDIA_BEGIN_ID in pad_ids
    assert _MEDIA_CONTENT_ID in pad_ids
    assert _MEDIA_END_ID in pad_ids
    assert torch.equal(
        pad_extra["multimodal_data"]["image"]["pixel_values"],
        text_extra["multimodal_data"]["image"]["pixel_values"],
    )
    assert torch.equal(
        pad_extra["multimodal_data"]["image"]["image_grid_thw"],
        text_extra["multimodal_data"]["image"]["image_grid_thw"],
    )
    assert pad_extra["multimodal_input"] == text_extra["multimodal_input"]


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
@pytest.mark.parametrize(
    "template",
    [
        "<|media_pad|> and <|media_pad|>.",
        "<|media_pad|><|media_pad|>Adjacent.",
    ],
)
def test_tokenized_multiple_and_adjacent_media_pads_preserve_order_and_hashing(
    processor_cls, template
):
    from tensorrt_llm.inputs import create_input_processor_with_hash
    from tensorrt_llm.sampling_params import SamplingParams

    proc, tokenizer = _fake_kimi_processor(processor_cls)
    wrapped = create_input_processor_with_hash(proc)
    img_a = Image.new("RGB", (56, 28), color=(1, 2, 3))
    img_b = Image.new("RGB", (84, 56), color=(4, 5, 6))

    text_template = template.replace("<|media_pad|>", "<|kimi_image_placeholder|>")
    text_ids, text_extra = wrapped(
        {"prompt": text_template, "multi_modal_data": {"image": [img_a, img_b]}},
        SamplingParams(),
    )
    pad_prompt_ids = tokenizer.encode(template, add_special_tokens=True)
    pad_ids, pad_extra = wrapped(
        {"prompt_token_ids": pad_prompt_ids, "multi_modal_data": {"image": [img_a, img_b]}},
        SamplingParams(),
    )

    assert pad_ids == text_ids
    assert pad_extra["multimodal_input"].multimodal_lengths == [
        proc.get_num_tokens_per_image(image=img_a),
        proc.get_num_tokens_per_image(image=img_b),
    ]
    assert (
        pad_extra["multimodal_input"].multimodal_positions
        == text_extra["multimodal_input"].multimodal_positions
    )


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
def test_tokenized_legacy_kimi_image_placeholder_remains_supported(processor_cls):
    proc, tokenizer = _fake_kimi_processor(processor_cls)
    img_a = Image.new("RGB", (28, 28), color=(9, 8, 7))
    img_b = Image.new("RGB", (56, 56), color=(6, 5, 4))
    prompt = "<|kimi_image_placeholder|> first <|kimi_image_placeholder|> second"

    text_ids, _ = proc({"prompt": prompt, "multi_modal_data": {"image": [img_a, img_b]}}, None)
    token_ids = tokenizer.encode(prompt, add_special_tokens=True)
    expanded_ids, extra = proc(
        {"prompt_token_ids": token_ids, "multi_modal_data": {"image": [img_a, img_b]}}, None
    )

    assert expanded_ids == text_ids
    assert "image" in extra["multimodal_data"]


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
def test_tokenized_media_pad_preserves_literal_placeholder_text_in_user_content(processor_cls):
    proc, tokenizer = _fake_kimi_processor(processor_cls)
    image = Image.new("RGB", (28, 28), color=(5, 6, 7))
    # User text literally contains "<|kimi_image_placeholder|>", while the structural
    # image marker is a single <|media_pad|> token.
    prompt_ids = tokenizer.encode(
        "<|media_pad|> literal <|kimi_image_placeholder|> text", add_special_tokens=True
    )

    expanded_ids, _ = proc(
        {"prompt_token_ids": prompt_ids, "multi_modal_data": {"image": [image]}}, None
    )

    assert expanded_ids.count(_MEDIA_PAD_ID) == proc.get_num_tokens_per_image(image=image)
    assert any(
        expanded_ids[i : i + len(_KIMI_NATIVE_PLACEHOLDER_IDS)] == _KIMI_NATIVE_PLACEHOLDER_IDS
        for i in range(len(expanded_ids) - len(_KIMI_NATIVE_PLACEHOLDER_IDS) + 1)
    )


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
@pytest.mark.parametrize(
    ("prompt_text", "num_images"),
    [
        ("<|media_pad|> only one", 2),
        ("<|media_pad|><|media_pad|> too many", 1),
        ("no placeholder at all", 1),
        ("<|media_pad|> and <|kimi_image_placeholder|>", 2),
    ],
)
def test_tokenized_placeholder_count_mismatch_raises(processor_cls, prompt_text, num_images):
    proc, tokenizer = _fake_kimi_processor(processor_cls)
    images = [Image.new("RGB", (28, 28)) for _ in range(num_images)]
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)

    with pytest.raises(ValueError, match="placeholder"):
        proc({"prompt_token_ids": prompt_ids, "multi_modal_data": {"image": images}}, None)


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
def test_tokenized_text_only_and_unsupported_modality(processor_cls):
    proc, tokenizer = _fake_kimi_processor(processor_cls)
    text_ids = tokenizer.encode("plain text", add_special_tokens=True)

    out_ids, extra = proc(
        {"prompt_token_ids": text_ids, "multi_modal_data": {"image": []}},
        SimpleNamespace(truncate_prompt_tokens=4),
    )
    assert out_ids == text_ids[-4:]
    assert extra == {}

    with pytest.raises(ValueError, match="requires a corresponding image"):
        proc(
            {"prompt_token_ids": [_MEDIA_PAD_ID], "multi_modal_data": {"image": []}},
            None,
        )

    with pytest.raises(ValueError, match="image inputs only"):
        proc(
            {
                "prompt_token_ids": [_MEDIA_PAD_ID],
                "multi_modal_data": {"video": [Image.new("RGB", (28, 28))]},
            },
            None,
        )


def test_tokenized_media_pad_fallback_without_sentinel_token():
    proc, tokenizer = _fake_kimi_processor(K31InputProcessor, include_sep=False, add_bos=True)
    img_a = Image.new("RGB", (28, 28), color=(1, 1, 1))
    img_b = Image.new("RGB", (56, 28), color=(2, 2, 2))
    text_ids, _ = proc(
        {
            "prompt": "<|kimi_image_placeholder|><|kimi_image_placeholder|>Done",
            "multi_modal_data": {"image": [img_a, img_b]},
        },
        None,
    )
    pad_prompt_ids = tokenizer.encode("<|media_pad|><|media_pad|>Done", add_special_tokens=True)
    pad_ids, _ = proc(
        {"prompt_token_ids": pad_prompt_ids, "multi_modal_data": {"image": [img_a, img_b]}},
        None,
    )

    assert pad_ids == text_ids


def test_expand_prompt_token_ids_for_mm_and_alternative_placeholder_contract():
    proc, tokenizer = _fake_kimi_processor(K31InputProcessor)
    assert proc.get_alternative_placeholder_token_ids("image") == ((_MEDIA_PAD_ID,),)
    assert proc.get_alternative_placeholder_token_ids("video") == ()
    assert proc.get_text_with_mm_placeholders({"image": 2}) == (
        "<|kimi_image_placeholder|><|kimi_image_placeholder|>"
    )

    image = Image.new("RGB", (56, 28))
    prompt_ids = tokenizer.encode("<|media_pad|>Hi", add_special_tokens=True)
    expanded, updates = proc.expand_prompt_token_ids_for_mm(
        prompt_ids,
        [2],
        mm_data={"image": [image]},
    )
    assert updates is None
    assert expanded.count(_MEDIA_PAD_ID) == 2
    assert _MEDIA_BEGIN_ID in expanded and _MEDIA_END_ID in expanded
