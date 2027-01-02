# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multimodal panel and MMMU evaluation helpers for Mistral 5 Flash.

Modeled on ``mistral_large4/multimodal.py``: checks Tekken v15 ``[IMG]`` / ``[IMG_END]``
prompt expansion, single- and multi-image visual understanding, and structured JSON output.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
from tensorrt_llm.sampling_params import GuidedDecodingParams

from ...accuracy_core import MMMU

ANSWER_TOKENS = 1024
IMAGE_SIZE = (224, 168)

_COLOR_SCHEMA = {
    "type": "object",
    "properties": {"color": {"type": "string", "enum": ["red", "blue", "green"]}},
    "required": ["color"],
    "additionalProperties": False,
}
_COLORS = re.compile(r"\b(red|blue|green|yellow|orange|purple|pink|brown|gray|grey)\b")
_REFUSAL = re.compile(r"can't|cannot|don't|didn't|unable|blank|not see")
_PREFIX = (
    "You are checking a test image. Look at the picture carefully, ignore the white background "
    "and answer only the question that follows the image, with no explanation."
)


def image_part(image: Image.Image) -> dict[str, Any]:
    buf = BytesIO()
    image.save(buf, "PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()},
    }


def text_part(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def draw_shape(kind: str, size: tuple[int, int], color: str) -> Image.Image:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    width, height = size
    margin = max(8, min(width, height) // 8)
    bounds = (margin, margin, width - margin - 1, height - margin - 1)
    if kind == "circle":
        draw.ellipse(bounds, fill=color)
    elif kind == "square":
        draw.rectangle(bounds, fill=color)
    else:
        draw.polygon(
            [
                (width // 2, margin),
                (width - margin - 1, height - margin - 1),
                (margin, height - margin - 1),
            ],
            fill=color,
        )
    return image


def native_prompt(
    llm: Any,
    messages: list[dict[str, Any]],
    images: list[Image.Image],
    *,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    ids = llm.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        return_tensors=None,
        reasoning_effort=reasoning_effort,
    )
    assert len(ids) + ANSWER_TOKENS <= llm.args.max_seq_len, (
        f"Image prompt length ({len(ids)}) + {ANSWER_TOKENS} exceeds max_seq_len ({llm.args.max_seq_len})"
    )
    prompt: dict[str, Any] = {"prompt_token_ids": ids}
    if images:
        prompt["multi_modal_data"] = {"image": images}
    return prompt


def image_token_ids(llm: Any) -> tuple[int, int]:
    """Return Tekken v15 ``([IMG], [IMG_END])`` control token ids."""
    tekken = llm.tokenizer.tokenizer
    lookup = getattr(tekken, "get_special_token", None) or tekken.get_control_token
    return lookup("[IMG]"), lookup("[IMG_END]")


def image_spans(ids: list[int], img_id: int, img_end_id: int) -> list[tuple[int, int]]:
    """Return ``(start_idx, end_idx)`` for every ``[IMG]...[IMG_END]`` span in ``ids``."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for pos, tok in enumerate(ids):
        if tok == img_id and start is None:
            start = pos
        elif tok == img_end_id:
            assert start is not None, "[IMG_END] encountered without matching [IMG]"
            spans.append((start, pos))
            start = None
    assert start is None, "Unclosed [IMG] span missing [IMG_END]"
    return spans


def strip_reasoning(text: str, reasoning_parser: str = "mistral_large_4") -> str:
    """Strip any leading reasoning block and return the final answer string."""
    parsed = ReasoningParserFactory.create_reasoning_parser(reasoning_parser).parse(text)
    return parsed.content if parsed.content is not None else text


def color_answer_matches(text: str, expected: list[str]) -> bool:
    answer = text.lower().replace("\u2019", "'")
    if _REFUSAL.search(answer):
        return False
    words = _COLORS.findall(answer)
    runs = [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]
    return (
        bool(runs)
        and len(runs) % len(expected) == 0
        and runs == expected * (len(runs) // len(expected))
    )


def mmmu_evaluator_kwargs(
    *,
    reasoning_parser: str = "mistral_large_4",
    reasoning_effort: str = "low",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Build standard ``extra_evaluator_kwargs`` for MMMU with Tekken v15 chat templates."""
    kwargs: dict[str, Any] = dict(
        dataset_path=os.environ.get("TRTLLM_MMMU_DATA", MMMU.DATASET_DIR),
        reasoning_parser=reasoning_parser,
        chat_template_kwargs={"reasoning_effort": reasoning_effort},
        preserve_caller_max_tokens=True,
    )
    if output_dir is not None:
        kwargs["log_samples"] = True
        kwargs["output_path"] = str(output_dir.with_suffix(".json"))
        kwargs["output_dir"] = str(output_dir)
    return kwargs


def evaluate_panel(
    llm: Any,
    output_dir: Path,
    *,
    reasoning_effort: str = "low",
    reasoning_parser: str = "mistral_large_4",
) -> dict[str, Any]:
    """Run synthetic single-image, dual-image, and JSON-schema multimodal checks."""
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    red = draw_shape("circle", IMAGE_SIZE, "red")
    blue = draw_shape("square", IMAGE_SIZE, "blue")
    img_id, img_end_id = image_token_ids(llm)

    cases = [
        (
            "single-red",
            [
                {
                    "role": "user",
                    "content": [
                        text_part(_PREFIX),
                        image_part(red),
                        text_part("What color is the large shape? One color word."),
                    ],
                }
            ],
            [red],
            ["red"],
        ),
        (
            "pair-red-blue",
            [
                {
                    "role": "user",
                    "content": [
                        text_part(_PREFIX),
                        image_part(red),
                        image_part(blue),
                        text_part("Name the color of the first shape, then the second."),
                    ],
                }
            ],
            [red, blue],
            ["red", "blue"],
        ),
    ]

    sampling = SamplingParams(max_tokens=ANSWER_TOKENS, temperature=0.0, skip_special_tokens=False)
    records = []
    for name, messages, images, expected in cases:
        prompt = native_prompt(llm, messages, images, reasoning_effort=reasoning_effort)
        spans = image_spans(prompt["prompt_token_ids"], img_id, img_end_id)
        if len(spans) != len(images):
            failures.append(f"FAIL: {name}: expected {len(images)} image spans, got {len(spans)}")
            continue
        out = llm.generate(prompt, sampling, use_tqdm=False)
        raw_text = out.outputs[0].text
        answer = strip_reasoning(raw_text, reasoning_parser=reasoning_parser)
        ok = color_answer_matches(answer, expected)
        records.append({"name": name, "expected": expected, "answer": answer, "ok": ok})
        if not ok:
            failures.append(f"FAIL: {name}: expected {expected}, got {answer!r}")

    # Guided JSON decoding over an image prompt when xgrammar is enabled.
    if getattr(llm.args, "guided_decoding_backend", None) == "xgrammar":
        json_prompt = native_prompt(
            llm,
            [
                {
                    "role": "user",
                    "content": [
                        text_part(_PREFIX),
                        image_part(red),
                        text_part("What color is the large shape? Answer in JSON."),
                    ],
                }
            ],
            [red],
            reasoning_effort=reasoning_effort,
        )
        out = llm.generate(
            json_prompt,
            SamplingParams(
                max_tokens=64,
                temperature=0.0,
                guided_decoding=GuidedDecodingParams(json=_COLOR_SCHEMA),
            ),
            use_tqdm=False,
        )
        text = out.outputs[0].text
        try:
            parsed = json.loads(text)
            if parsed.get("color") != "red":
                failures.append(f"FAIL: structured: unexpected JSON {parsed!r}")
        except json.JSONDecodeError as exc:
            failures.append(f"FAIL: structured: invalid JSON {text!r} ({exc})")

    summary = {
        "seconds": time.monotonic() - started,
        "cases": len(cases),
        "records": records,
        "failures": failures,
    }
    (output_dir / "mm_panel_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
