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
        "kimi_k31_pro_nvfp4__sm_10x__default",
    ],
)
def test_only_context_media_need_a_local_tower(target: str) -> None:
    modeling = import_module(f"tensorrt_llm._torch.modeling_v2.models.kimi_k31.{target}.modeling")
    image = MultimodalParams(multimodal_data={"image": _payload((1, 2, 2))})
    positions = MultimodalParams(multimodal_data={"mrope_config": {}})
    assert modeling.image_embeddings(None, [positions, image], num_contexts=1) == []
    assert modeling.image_embeddings(None, [image], num_contexts=0) == []
    with pytest.raises(NotImplementedError, match="no vision tower"):
        modeling.image_embeddings(None, [image], num_contexts=1)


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


def test_k31_rejects_reversed_image_references() -> None:
    from tensorrt_llm.inputs import create_input_processor_with_hash
    from tensorrt_llm.sampling_params import SamplingParams

    proc, tok = _fake_kimi_processor(K31InputProcessor)
    wrapped = create_input_processor_with_hash(proc)
    images = [Image.new("RGB", (28, 28), color) for color in ("red", "blue")]
    prompt = "<|kimi_image_placeholder|> then <|kimi_image_placeholder|>"
    for form in ({"prompt": prompt}, {"prompt_token_ids": tok.encode(prompt)}):
        with pytest.raises(ValueError, match="prompt item order"):
            wrapped(
                {
                    **form,
                    "multi_modal_data": {"image": images},
                    "mm_item_order": [{"modality": "image", "index": i} for i in (1, 0)],
                },
                SamplingParams(),
            )


@pytest.mark.parametrize(
    "processor_cls", [K31InputProcessor, modeling_kimi_k3_vl.KimiK3InputProcessor]
)
def test_tokenized_media_pad_and_legacy_placeholder_match_text_prompt(processor_cls):
    from unittest.mock import patch

    import numpy as np

    from tensorrt_llm.inputs import create_input_processor_with_hash
    from tensorrt_llm.sampling_params import SamplingParams

    proc, tok = _fake_kimi_processor(processor_cls)
    wrapped = create_input_processor_with_hash(proc)
    imgs = [Image.new("RGB", (56, 28), color=(1, 2, 3)), Image.new("RGB", (84, 56))]

    text_prompt = "<|kimi_image_placeholder|><|kimi_image_placeholder|>Done."
    with patch.object(torch, "tensor", wraps=torch.tensor) as convert:
        text_ids, text_extra = wrapped(
            {"prompt": text_prompt, "multi_modal_data": {"image": imgs}}, SamplingParams()
        )
    assert any(
        isinstance(call.args[0], np.ndarray)
        and call.args[0].dtype == np.int32
        and call.args[0].tolist() == text_ids
        for call in convert.call_args_list
        if call.args and call.kwargs.get("dtype") == torch.int32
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


def _fake_kimi_tiktoken():
    class TikTokenTokenizer:
        do_lower_case = False
        split_special_tokens = False

        def __init__(self):
            self.added = {"<|im_user|>": 1001, "<|im_end|>": 1002, "<|im_assistant|>": 1003}
            self.all_special_tokens = list(self.added)
            self.added_tokens_decoder = {
                tid: SimpleNamespace(lstrip=False, rstrip=False, single_word=False)
                for tid in self.added.values()
            }
            self.encode_calls = []

        def get_added_vocab(self):
            return dict(self.added)

        def encode(self, piece: str):
            self.encode_calls.append(piece)
            return [ord(ch) for ch in piece]

        def prepare_for_model(self, ids, add_special_tokens=True):
            return {"input_ids": ([999] + list(ids)) if add_special_tokens else list(ids)}

    TikTokenTokenizer.__module__ = "kimi_ckpt.tokenization_kimi"
    return TikTokenTokenizer()


def test_kimi_prompt_encoder_prefix_cache_exact_and_reuses_prefix(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import KimiPromptEncoder

    tok = _fake_kimi_tiktoken()
    enc = KimiPromptEncoder(tok)
    enc_uncached = KimiPromptEncoder(_fake_kimi_tiktoken())

    turn1 = "<|im_user|>" + ("alpha beta gamma " * 90) + "<|im_end|><|im_assistant|>"
    turn2 = turn1 + "answer one<|im_end|><|im_user|>follow up<|im_end|><|im_assistant|>"
    branch = turn1 + "branch alt<|im_end|><|im_assistant|>"

    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "0")
    ref1 = enc_uncached(turn1)
    ref2 = enc_uncached(turn2)
    ref_b = enc_uncached(branch)

    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "1")
    out1 = enc(turn1)
    assert out1 == ref1
    tok.encode_calls.clear()

    # Multi-turn append encodes ONLY the new suffix pieces (zero re-encoding of turn1).
    out2 = enc(turn2)
    assert out2 == ref2
    assert tok.encode_calls == ["answer one", "follow up"]

    # Subagent branch off turn1 also hits cached turn1 prefix and stays bit-exact.
    tok.encode_calls.clear()
    out_b = enc(branch)
    assert out_b == ref_b
    assert tok.encode_calls == ["branch alt"]

    # Mutating added vocab clears the prefix cache cleanly.
    tok.added["<|im_sys|>"] = 1004
    tok.all_special_tokens.append("<|im_sys|>")
    tok.added_tokens_decoder[1004] = SimpleNamespace(lstrip=False, rstrip=False, single_word=False)
    tok.encode_calls.clear()
    assert enc(turn1) == ref1
    assert len(tok.encode_calls) == 1


def test_kimi_chat_segment_cache_bit_exact_and_reuses_segments(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import KimiPromptEncoder

    class TikTokenTokenizer:
        def __init__(self):
            self.added = {"<|im_user|>": 1001, "<|im_end|>": 1002}
            self.piece_calls = []

        def get_added_vocab(self):
            return dict(self.added)

        def _encode_text_piece(self, text: str, *, allow_special_tokens: bool = False):
            self.piece_calls.append((allow_special_tokens, text))
            if allow_special_tokens and text in self.added:
                return [self.added[text]]
            return [ord(ch) for ch in text]

        def _encode_chat_segments(self, segments):
            out = []
            for seg in segments:
                out.extend(
                    self._encode_text_piece(seg.text, allow_special_tokens=seg.allow_special)
                )
            return out

    TikTokenTokenizer.__module__ = "kimi_ckpt.tokenization_kimi"
    tok = TikTokenTokenizer()
    KimiPromptEncoder(tok)

    def _seg(text, allow_special=False):
        return SimpleNamespace(text=text, allow_special=allow_special)

    turn1 = [_seg("<|im_user|>", True), _seg("hello world " * 50), _seg("<|im_end|>", True)]
    turn2 = turn1 + [_seg("<|im_user|>", True), _seg("new follow up"), _seg("<|im_end|>", True)]
    # Same text with allow_special=False vs True must remain distinct keys!
    literal_ctrl = [_seg("<|im_user|>", False)]

    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "0")
    ref1 = tok._encode_chat_segments(turn1)
    ref2 = tok._encode_chat_segments(turn2)
    ref_lit = tok._encode_chat_segments(literal_ctrl)

    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "1")
    tok.piece_calls.clear()
    assert tok._encode_chat_segments(turn1) == ref1
    assert len(tok.piece_calls) == 3

    # Turn 2 reuses every turn1 segment and encodes ONLY the 1 new text segment!
    tok.piece_calls.clear()
    assert tok._encode_chat_segments(turn2) == ref2
    assert tok.piece_calls == [(False, "new follow up")]

    # Literal control string with allow_special=False does NOT collide with allow_special=True!
    tok.piece_calls.clear()
    assert tok._encode_chat_segments(literal_ctrl) == ref_lit
    assert ref_lit != [1001]
    assert tok.piece_calls == [(False, "<|im_user|>")]

    # Added-vocab mutation invalidates cleanly.
    tok.added["<|im_sys|>"] = 1003
    tok.piece_calls.clear()
    assert tok._encode_chat_segments(turn1) == ref1
    assert len(tok.piece_calls) == 3


def test_kimi_conversation_prefix_cache_exact_across_turns_branches_and_tools(monkeypatch):
    import json

    import numpy as np

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import KimiPromptEncoder

    EOM_ID = 163586
    OPEN_ID = 163587
    CLOSE_ID = 163588
    SEP_ID = 163589

    class TikTokenTokenizer:
        special_tokens = {
            "<|end_of_msg|>": EOM_ID,
            "<|open|>": OPEN_ID,
            "<|close|>": CLOSE_ID,
            "<|sep|>": SEP_ID,
        }

        def __init__(self):
            self.added = dict(self.special_tokens)
            self.apply_calls = []

        def get_added_vocab(self):
            return dict(self.added)

        @staticmethod
        def _split_whitespaces_or_nonwhitespaces(s: str, max_consecutive_slice_len: int):
            cur_len = 0
            cur_sp = s[0].isspace() if s else False
            start = 0
            for i, ch in enumerate(s):
                now_sp = ch.isspace()
                if cur_sp ^ now_sp:
                    cur_len = 1
                    cur_sp = now_sp
                else:
                    cur_len += 1
                    if cur_len > max_consecutive_slice_len:
                        yield s[start:i]
                        start = i
                        cur_len = 1
            yield s[start:]

        def _encode_text_piece(self, text: str, *, allow_special_tokens: bool = False):
            out = []
            for piece in self._split_whitespaces_or_nonwhitespaces(text, 25_000):
                if allow_special_tokens and piece in self.added:
                    out.append(self.added[piece])
                else:
                    out.extend(ord(ch) for ch in piece)
            return out

        def _encode_chat_segments(self, segments):
            out = []
            for seg in segments:
                out.extend(
                    self._encode_text_piece(seg.text, allow_special_tokens=seg.allow_special)
                )
            return out

        def apply_chat_template(
            self,
            conversation,
            tools=None,
            tokenize=False,
            add_generation_prompt=True,
            thinking=True,
            padding=False,
            truncation=False,
            max_length=None,
            return_tensors=None,
            return_dict=False,
            **kwargs,
        ):
            self.apply_calls.append(len(conversation))
            kwargs = dict(kwargs)
            kwargs.setdefault("thinking_effort", "max")
            segs = []
            if tools:
                segs.append(
                    SimpleNamespace(text=json.dumps(tools, sort_keys=True), allow_special=False)
                )
                segs.append(SimpleNamespace(text="<|end_of_msg|>", allow_special=True))
            if thinking and kwargs.get("thinking_effort") in {"low", "medium", "high", "max"}:
                segs.append(
                    SimpleNamespace(text=f"effort={kwargs['thinking_effort']}", allow_special=False)
                )
                segs.append(SimpleNamespace(text="<|end_of_msg|>", allow_special=True))
            # Reorder consecutive tool runs against preceding assistant tool_calls by id.
            last_tc = {}
            i = 0
            while i < len(conversation):
                m = conversation[i]
                role = m["role"]
                if role == "assistant":
                    last_tc = {
                        tc["id"]: (idx, tc["function"]["name"])
                        for idx, tc in enumerate(m.get("tool_calls") or (), start=1)
                    }
                    asst_txt = f"asst:{m.get('content', '')}:{m.get('reasoning_content', '')}"
                    segs.append(SimpleNamespace(text=asst_txt, allow_special=False))
                    segs.append(SimpleNamespace(text="<|end_of_msg|>", allow_special=True))
                    i += 1
                elif role == "tool":
                    run = []
                    while i < len(conversation) and conversation[i]["role"] == "tool":
                        tm = conversation[i]
                        pos, tname = last_tc.get(tm.get("tool_call_id"), (999, tm.get("name", "")))
                        run.append((pos, len(run), tname, tm.get("content", "")))
                        i += 1
                    run.sort(key=lambda x: (x[0], x[1]))
                    for _, _, tname, content in run:
                        segs.append(
                            SimpleNamespace(text=f"tool:{tname}:{content}", allow_special=False)
                        )
                        segs.append(SimpleNamespace(text="<|end_of_msg|>", allow_special=True))
                else:
                    segs.append(
                        SimpleNamespace(text=f"{role}:{m.get('content', '')}", allow_special=False)
                    )
                    segs.append(SimpleNamespace(text="<|end_of_msg|>", allow_special=True))
                    i += 1
            if kwargs.get("tool_choice") in ("required", "none"):
                segs.append(
                    SimpleNamespace(text=f"tc={kwargs['tool_choice']}", allow_special=False)
                )
                segs.append(SimpleNamespace(text="<|end_of_msg|>", allow_special=True))
            if add_generation_prompt:
                segs.append(SimpleNamespace(text="<|open|>", allow_special=True))
                segs.append(
                    SimpleNamespace(text="think" if thinking else "response", allow_special=False)
                )
                segs.append(SimpleNamespace(text="<|sep|>", allow_special=True))
            if not tokenize:
                return "".join(s.text for s in segs)
            return self._encode_chat_segments(segs)

    TikTokenTokenizer.__module__ = "kimi_ckpt.tokenization_kimi"
    tok = TikTokenTokenizer()
    KimiPromptEncoder(tok)

    tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    base = [
        {"role": "system", "content": "system prompt " * 20},
        {"role": "user", "content": "check <|end_of_msg|> literally in user text"},
        {
            "role": "assistant",
            "reasoning_content": "step 1",
            "content": "",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                {"id": "t2", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "t2", "name": "bash", "content": "out2"},
    ]
    # Turn 2 appends a second tool response that reorders BEFORE t2!
    turn2_tool_append = base + [
        {"role": "tool", "tool_call_id": "t1", "name": "bash", "content": "out1"}
    ]
    # Turn 3 extends normally with assistant + user
    turn3 = turn2_tool_append + [
        {"role": "assistant", "reasoning_content": "step 2", "content": "ans"},
        {"role": "user", "content": "follow up"},
    ]
    # Branch from base with a different user message
    branch = base[:2] + [{"role": "user", "content": "subagent branch"}]

    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "0")
    ref_base = tok.apply_chat_template(base, tools=tools, tokenize=True, add_generation_prompt=True)
    ref_t2 = tok.apply_chat_template(
        turn2_tool_append, tools=tools, tokenize=True, add_generation_prompt=True
    )
    ref_t3 = tok.apply_chat_template(
        turn3, tools=tools, tokenize=True, add_generation_prompt=True, tool_choice="required"
    )
    ref_br = tok.apply_chat_template(branch, tools=tools, tokenize=True, add_generation_prompt=True)

    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "1")
    # Warm up cache on base
    out_base_i32 = tok._apply_chat_template_i32(
        base, tools=tools, tokenize=True, add_generation_prompt=True
    )
    assert isinstance(out_base_i32, np.ndarray) and out_base_i32.dtype == np.int32
    assert out_base_i32.tolist() == ref_base

    # Appending tool message backs cut up to the assistant message so tool reordering is exact!
    tok.apply_calls.clear()
    out_t2_i32 = tok._apply_chat_template_i32(
        turn2_tool_append, tools=tools, tokenize=True, add_generation_prompt=True
    )
    assert out_t2_i32.tolist() == ref_t2
    assert max(tok.apply_calls) == 3  # only assistant + 2 tool messages re-rendered

    # Turn 3 renders ONLY the 2 new tail messages (and footer)!
    tok.apply_calls.clear()
    out_t3_i32 = tok._apply_chat_template_i32(
        turn3, tools=tools, tokenize=True, add_generation_prompt=True, tool_choice="required"
    )
    assert out_t3_i32.tolist() == ref_t3
    assert max(tok.apply_calls) == 2

    # Mid-conversation branch renders ONLY the 1 new branched message!
    tok.apply_calls.clear()
    out_br = tok.apply_chat_template(branch, tools=tools, tokenize=True, add_generation_prompt=True)
    assert isinstance(out_br, list) and out_br == ref_br
    assert max(tok.apply_calls) == 1

    # Fast whitespace splitter matches exact split behavior on both short and long runs.
    assert list(tok._split_whitespaces_or_nonwhitespaces("a" * 100, 25_000)) == ["a" * 100]
    long_blob = "x" * 30 + " " * 20 + "y" * 35
    assert list(tok._split_whitespaces_or_nonwhitespaces(long_blob, 15)) == [
        "x" * 15,
        "x" * 15 + " " * 15,
        " " * 5 + "y" * 15,
        "y" * 15,
        "y" * 5,
    ]


@pytest.mark.cpu_only
def test_conv_cache_reordered_tool_run_shorter_prefix_no_wrong_result() -> None:
    """Caching a reordered tool-result run must not substitute the wrong tool result on a shorter prefix."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import _safe_prefix_cut

    cached = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "t2", "type": "function", "function": {"name": "g", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "t2", "content": "out2"},
        {"role": "tool", "tool_call_id": "t1", "content": "out1"},
    ]
    shorter = cached[:3]
    common = 3
    # Incoming tail is empty so `_safe_prefix_cut(shorter, 3) == 3`, but cutting `cached` at 3
    # splits a reordered tool-result run and must back up before the assistant turn (cut == 1).
    assert _safe_prefix_cut(shorter, common) == 3
    assert _safe_prefix_cut(cached, common) == 1
    assert min(_safe_prefix_cut(shorter, common), _safe_prefix_cut(cached, common)) == 1


@pytest.mark.cpu_only
def test_fast_whitespace_splitter_linear_on_structured_and_prose_inputs(monkeypatch) -> None:
    """Verify the installed whitespace splitter matches reference segmentation across prose,
    long multiline structured records, boundary runs, mixed Unicode whitespace, empty strings,
    and nonpositive limits (both with prefix caching enabled and disabled), while keeping the
    long-run regex anchored to run starts so interior scans stay O(N)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import (
        KimiPromptEncoder,
        _install_kimi_chat_segment_cache,
        _long_run_pattern,
    )

    def _ref_split(s: str, max_consecutive_slice_len: int):
        cur_len = 0
        cur_sp = s[0].isspace() if s else False
        start = 0
        for i, ch in enumerate(s):
            now_sp = ch.isspace()
            if cur_sp ^ now_sp:
                cur_len = 1
                cur_sp = now_sp
            else:
                cur_len += 1
                if cur_len > max_consecutive_slice_len:
                    yield s[start:i]
                    start = i
                    cur_len = 1
        yield s[start:]

    class TikTokenTokenizer:
        __module__ = "fake_kimi.tokenization_kimi"
        _split_whitespaces_or_nonwhitespaces = staticmethod(_ref_split)

        def _encode_chat_segments(self, segments):
            return []

        def _encode_text_piece(self, text, *, allow_special_tokens=False):
            return []

        def get_added_vocab(self):
            return {}

    tok = TikTokenTokenizer()
    _install_kimi_chat_segment_cache(tok)
    assert tok._split_whitespaces_or_nonwhitespaces is not _ref_split

    # 96 KiB ordinary word-separated prose and 96 KiB multiline structured records with runs
    # just below the 25,000-character split limit (previously triggered quadratic regex scanning).
    prose_96k = ("The quick brown fox jumps over the lazy dog. " * 2200)[:98_304]
    structured_96k = (("field=value;id=1234567890;" * 920 + "\n") * 5)[:98_304]
    ws_96k = ((" " * 24_000 + "x") * 4 + " " * 2300)[:98_304]
    mixed_unicode = "\u00a0" * 15 + "a" * 16 + "\u2003\t\r\n" + "b" * 15 + " " * 16 + "c" * 31

    cases = [
        (prose_96k, 25_000),
        (structured_96k, 25_000),
        (ws_96k, 25_000),
        ("a" * 15, 15),
        ("a" * 16, 15),
        (" " * 15, 15),
        (" " * 16, 15),
        ("a" * 15 + " " * 15 + "b" * 15, 15),
        ("a" * 15 + " " * 16 + "b" * 16, 15),
        (mixed_unicode, 15),
        ("", 15),
        ("abc def", 0),
        ("abc def", -1),
    ]

    for cache_flag in ("1", "0"):
        monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", cache_flag)
        assert KimiPromptEncoder._prefix_cache_enabled() is (cache_flag == "1")
        for text, limit in cases:
            got = list(tok._split_whitespaces_or_nonwhitespaces(text, limit))
            ref = list(_ref_split(text, limit))
            assert got == ref

    # Deterministic O(N) anchoring check: `_long_run_pattern(limit)` must match ONLY at a run
    # start and never from an interior position of a homogeneous run.
    pat = _long_run_pattern(15)
    assert pat.match("a" * 16, pos=0) is not None
    assert pat.match("a" * 20, pos=1) is None
    assert pat.match(" " * 16, pos=0) is not None
    assert pat.match(" " * 20, pos=1) is None
    assert pat.search("a" * 15 + "\n" + "b" * 15) is None
    assert pat.search("a" * 15 + "\n" + "b" * 16) is not None


@pytest.mark.cpu_only
def test_conv_cache_distinguishes_explicit_none_footer_kwarg(monkeypatch) -> None:
    """Explicit tool_choice=None must not collide in the footer cache with omitted tool_choice."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import (
        _install_kimi_chat_segment_cache,
    )

    class TikTokenTokenizer:
        __module__ = "fake_kimi.tokenization_kimi"
        special_tokens = {"<|end_of_msg|>": 163586}

        def __init__(self):
            self.calls = []

        def get_added_vocab(self):
            return dict(self.special_tokens)

        def _encode_chat_segments(self, segments):
            return []

        def _encode_text_piece(self, text, *, allow_special_tokens=False):
            return []

        def apply_chat_template(self, conversation, **kwargs):
            self.calls.append((len(conversation), dict(kwargs)))
            base = [10, 163586] * len(conversation)
            if not kwargs.get("add_generation_prompt", False):
                return base
            if "tool_choice" in kwargs:
                return base + ([901] if kwargs["tool_choice"] is None else [902])
            return base + [900]

    tok = TikTokenTokenizer()
    _install_kimi_chat_segment_cache(tok)
    monkeypatch.setenv("TRTLLM_K31_PREFIX_TOKEN_CACHE", "1")
    msgs = [{"role": "user", "content": "hi"}]
    omitted = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    explicit_none = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, tool_choice=None
    )
    assert omitted[-1] == 900
    assert explicit_none[-1] == 901
