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

_KIMI_TOKENS = {
    "<|begin_of_text|>": 163584,
    "<|sep|>": 163588,
    "<|media_begin|>": 163602,
    "<|media_content|>": 163603,
    "<|media_end|>": 163604,
    "<|media_pad|>": 163605,
}
_KIMI_NATIVE_IDS = [27, 91, 74, 30223, 11947, 114136, 91, 29]


def _fake_kimi_processor(processor_cls, *, include_sep: bool = True, add_bos: bool = False):
    from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer

    added = {k: v for k, v in _KIMI_TOKENS.items() if include_sep or k != "<|sep|>"}
    id_to_tok = {v: k for k, v in added.items()}
    ordered = sorted(added, key=len, reverse=True)

    def encode(text: str, add_special_tokens: bool = True) -> list[int]:
        ids, idx = ([added["<|begin_of_text|>"]] if (add_special_tokens and add_bos) else []), 0
        while idx < len(text):
            if text.startswith("<|kimi_image_placeholder|>", idx):
                ids.extend(_KIMI_NATIVE_IDS)
                idx += len("<|kimi_image_placeholder|>")
            elif (m := next((t for t in ordered if text.startswith(t, idx)), None)) is not None:
                ids.append(added[m])
                idx += len(m)
            else:
                ids.append(1000 + ord(text[idx]))
                idx += 1
        return ids

    def decode(token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        i = 0
        while i < len(token_ids):
            if token_ids[i : i + len(_KIMI_NATIVE_IDS)] == _KIMI_NATIVE_IDS:
                out.append("<|kimi_image_placeholder|>")
                i += len(_KIMI_NATIVE_IDS)
            elif (tok := id_to_tok.get(token_ids[i])) is not None:
                if not skip_special_tokens:
                    out.append(tok)
                i += 1
            else:
                out.append(chr(token_ids[i] - 1000))
                i += 1
        return "".join(out)

    raw_tok = SimpleNamespace(
        all_special_tokens=list(added),
        get_added_vocab=lambda: dict(added),
        encode=encode,
        decode=decode,
    )
    tok = TransformersTokenizer(raw_tok)

    def hf_proc(*, medias, text: str, return_tensors: str = "pt"):
        updated, grids = text, []
        for media in medias:
            img = media["image"]
            assert isinstance(img, Image.Image), f"expected PIL.Image, got {type(img)}"
            w, h = img.size
            grids.append(
                (1, max(2, (h // _PATCH + 1) // 2 * 2), max(2, (w // _PATCH + 1) // 2 * 2))
            )
            block = f"<|media_begin|>image {w}x{h}<|media_content|><|media_pad|><|media_end|>"
            updated = updated.replace("<|kimi_image_placeholder|>", block, 1)
        total = sum(t * gh * gw for t, gh, gw in grids)
        return {
            "input_ids": torch.tensor([encode(updated, True)], dtype=torch.long),
            "pixel_values": torch.arange(total, dtype=torch.float32)
            .view(-1, 1, 1, 1)
            .expand(-1, 3, _PATCH, _PATCH),
            "grid_thws": torch.tensor(grids, dtype=torch.int64),
        }

    hf_proc.image_processor = SimpleNamespace(media_proc_cfg=_media_proc_cfg(65536))
    proc = processor_cls.__new__(processor_cls)
    proc._config = SimpleNamespace(
        model_type="kimi_k31" if processor_cls is K31InputProcessor else "kimi_k3",
        vocab_size=163840,
        media_placeholder_token_id=163605,
        image_placeholder="<|kimi_image_placeholder|>",
        vision_config=SimpleNamespace(patch_size=_PATCH, merge_kernel_size=(2, 2)),
    )
    proc._tokenizer, proc._processor, proc._dtype = tok, hf_proc, torch.bfloat16
    proc._media_placeholder_token_id, proc._multimodal_hashing_supported = 163605, None
    if processor_cls is K31InputProcessor:
        proc._encode_prompt = lambda text: encode(text, True)
    return proc, raw_tok


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
def test_tokenized_media_pad_and_legacy_placeholder_match_text_prompt(processor_cls):
    import numpy as np

    from tensorrt_llm.inputs import create_input_processor_with_hash
    from tensorrt_llm.sampling_params import SamplingParams

    proc, tok = _fake_kimi_processor(processor_cls)
    wrapped = create_input_processor_with_hash(proc)
    imgs = [Image.new("RGB", (56, 28), color=(1, 2, 3)), Image.new("RGB", (84, 56))]

    text_prompt = "<|kimi_image_placeholder|><|kimi_image_placeholder|>Done."
    text_ids, text_extra = wrapped(
        {"prompt": text_prompt, "multi_modal_data": {"image": imgs}}, SamplingParams()
    )
    # Bare adjacent <|media_pad|>, already-framed + bare mix, and legacy tokenized text all match.
    framed_and_bare = (
        "<|media_begin|>image 56x28<|media_content|><|media_pad|><|media_end|><|media_pad|>Done."
    )
    for token_ids in (
        tok.encode("<|media_pad|><|media_pad|>Done.", True),
        tok.encode(framed_and_bare, True),
        tok.encode(text_prompt, True),
    ):
        got_ids, got_extra = wrapped(
            {"prompt_token_ids": token_ids, "multi_modal_data": {"image": imgs}}, SamplingParams()
        )
        assert got_ids == text_ids
        assert got_extra["multimodal_input"] == text_extra["multimodal_input"]

    # Prompt ending in a bare pad + numpy array image works on both K3 and K3.1.
    pil_ids, _ = proc(
        {
            "prompt_token_ids": tok.encode("Hi<|media_pad|>", True),
            "multi_modal_data": {"image": [imgs[0]]},
        },
        None,
    )
    np_ids, _ = proc(
        {
            "prompt_token_ids": tok.encode("Hi<|media_pad|>", True),
            "multi_modal_data": {"image": [np.asarray(imgs[0])]},
        },
        None,
    )
    assert np_ids == pil_ids

    # Literal placeholder text is preserved when <|media_pad|> carries the structural slot.
    lit_ids, _ = proc(
        {
            "prompt_token_ids": tok.encode("<|media_pad|> <|kimi_image_placeholder|>", True),
            "multi_modal_data": {"image": [imgs[0]]},
        },
        None,
    )
    # 56 x 28 pixels are 4 x 2 patches; the 2 x 2 merge leaves two pads.
    assert lit_ids.count(163605) == pil_ids.count(163605) == 2
    assert any(
        lit_ids[i : i + len(_KIMI_NATIVE_IDS)] == _KIMI_NATIVE_IDS
        for i in range(len(lit_ids) - len(_KIMI_NATIVE_IDS) + 1)
    )
    assert proc.get_alternative_placeholder_token_ids("image") == ((163605,),)


def test_tokenized_media_pad_fallback_and_error_paths():
    proc, tok = _fake_kimi_processor(K31InputProcessor, include_sep=False)
    imgs = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]
    text_ids, _ = proc(
        {
            "prompt": "<|kimi_image_placeholder|><|kimi_image_placeholder|>Done",
            "multi_modal_data": {"image": imgs},
        },
        None,
    )
    assert (
        proc(
            {
                "prompt_token_ids": tok.encode("<|media_pad|><|media_pad|>Done", True),
                "multi_modal_data": {"image": imgs},
            },
            None,
        )[0]
        == text_ids
    )

    plain = tok.encode("plain text", True)
    assert proc(
        {"prompt_token_ids": plain, "multi_modal_data": {"image": []}},
        SimpleNamespace(truncate_prompt_tokens=4),
    ) == (plain[-4:], {})
    bare_tensor = torch.zeros((3, 28, 28), dtype=torch.uint8)
    bare_ids, _ = proc(
        {
            "prompt_token_ids": tok.encode("<|media_pad|>Hi", True),
            "multi_modal_data": {"image": bare_tensor},
        },
        None,
    )
    assert bare_ids.count(163605) == 1
    for bad_prompt, mm, match in [
        ("<|media_pad|> one", {"image": imgs}, "placeholder"),
        ("<|media_pad|> <|kimi_image_placeholder|>", {"image": imgs}, "placeholder"),
        ("<|media_pad|>", {"image": []}, "requires a corresponding image"),
        ("<|media_pad|>", {"video": bare_tensor}, "image inputs only"),
    ]:
        with pytest.raises(ValueError, match=match):
            proc({"prompt_token_ids": tok.encode(bad_prompt, True), "multi_modal_data": mm}, None)


def test_tokenized_media_pad_with_transformers_tokenizer_wrapper():
    from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer

    proc, inner_tok = _fake_kimi_processor(K31InputProcessor, include_sep=True)
    wrapped_tok = TransformersTokenizer(inner_tok)
    proc._tokenizer = wrapped_tok
    imgs = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]
    expected_ids, _ = proc(
        {
            "prompt": "<|kimi_image_placeholder|><|kimi_image_placeholder|>Done",
            "multi_modal_data": {"image": imgs},
        },
        None,
    )
    for prompt in (
        "<|media_pad|><|media_pad|>Done",
        "<|kimi_image_placeholder|><|kimi_image_placeholder|>Done",
    ):
        ids, extra = proc(
            {
                "prompt_token_ids": wrapped_tok.encode(prompt, True),
                "multi_modal_data": {"image": imgs},
            },
            None,
        )
        assert ids == expected_ids
        assert extra is not None
        assert tuple(extra["multimodal_data"]["image"]["image_grid_thw"].shape) == (2, 3)
