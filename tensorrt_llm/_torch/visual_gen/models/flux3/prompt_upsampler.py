# Copyright 2026 Black Forest Labs and The HuggingFace Team. All rights reserved.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The FLUX 3 prompt upsampler: BFL's Qwen3.5 fine-tune that rewrites a request as a caption.

Reference preparation and decoding follow src/flux3/pup.py of
https://github.com/black-forest-labs/flux-3-image-klein and the model card; the messages follow
Diffusers' upsample_prompt.
"""

import io
import json
import math
import os
from typing import Dict, Sequence, Tuple, Union

import PIL.Image
import torch
from PIL import ImageOps
from torch import nn
from transformers import AutoProcessor, LogitsProcessor, LogitsProcessorList, ProcessorMixin

from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.llmapi.utils import download_hf_model
from tensorrt_llm.logger import logger

MAX_NEW_TOKENS = 3584
# Longest upsampler prompt (system prompt, references and request), in tokens.
MAX_PROMPT_TOKENS = 8192
# BFL's presence penalty per mode, on generated tokens only.
PRESENCE_PENALTY = {"t2i": 1.5, "i2i": 0.0}
# The user turn of an edit: the reference images, then this text.
I2I_SCAFFOLD = (
    "Reference images follow in order (the first image, the second image, ...).\n"
    "User request: {instruction}\n"
    "Output the caption."
)
# References are resized to sides on a 32-pixel grid within a pixel budget per reference count.
REFERENCE_MULTIPLE = 32
MAX_ASPECT_RATIO = 200
JPEG_QUALITY = 92

ReferenceInput = Union[PIL.Image.Image, bytes]


def _reference_max_pixels(num_references: int) -> int:
    return {1: 1024 * 1024, 2: 724 * 724}.get(num_references, 512 * 512)


# Adapted from reference_size in BFL's flux3/pup.py.
def upsampler_reference_size(width: int, height: int, num_references: int) -> Tuple[int, int]:
    """(width, height) a reference is resized to: sides rounded to the grid, under the budget."""
    if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        raise ValueError(
            f"The aspect ratio of a {width}x{height} FLUX 3 reference image exceeds "
            f"{MAX_ASPECT_RATIO}:1, the prompt upsampler's limit."
        )

    def floor(value: float) -> int:
        return max(REFERENCE_MULTIPLE, math.floor(value / REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)

    budget = _reference_max_pixels(num_references)
    w = max(REFERENCE_MULTIPLE, round(width / REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)
    h = max(REFERENCE_MULTIPLE, round(height / REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)
    if w * h > budget:
        scale = math.sqrt(width * height / budget)
        w, h = floor(width / scale), floor(height / scale)
    if w * h > budget:
        if w == REFERENCE_MULTIPLE:
            h = floor(budget / w)
        else:
            w = floor(budget / h)
    return w, h


# Adapted from policy_reference in BFL's flux3/pup.py.
def prepare_upsampler_reference(image: ReferenceInput, num_references: int) -> PIL.Image.Image:
    """A reference as the upsampler saw references in training: RGB over white, resized with
    LANCZOS to its budget, then re-encoded as JPEG at quality 92.
    """
    if isinstance(image, bytes):
        image = PIL.Image.open(io.BytesIO(image))
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = PIL.Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = PIL.Image.alpha_composite(white, rgba)
    image = image.convert("RGB")
    size = upsampler_reference_size(image.width, image.height, num_references)
    if image.size != size:
        image = image.resize(size, PIL.Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return PIL.Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def resolve_prompt_upsampler(path: str) -> str:
    """A local upsampler directory as given, or the downloaded snapshot of a Hub model ID."""
    if not os.path.isdir(path):
        try:
            path = str(download_hf_model(path))
        except Exception as exc:
            raise ValueError(
                f"Could not resolve FLUX 3 pipeline_config.prompt_upsampler_path '{path}' as a "
                f"local path or HuggingFace Hub model ID: {exc}"
            ) from exc
    return path


def load_system_prompts(path: str) -> Dict[str, str]:
    """The t2i and i2i system prompts of the system_prompts.json shipped with the weights."""
    try:
        with open(os.path.join(path, "system_prompts.json")) as file:
            prompts = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not read system_prompts.json of the FLUX 3 prompt upsampler {path}: {exc}"
        ) from exc
    if not isinstance(prompts, dict) or not all(
        isinstance(prompts.get(mode), str) for mode in PRESENCE_PENALTY
    ):
        raise ValueError(
            f"FLUX 3 prompt upsampler {path} needs 't2i' and 'i2i' prompts in system_prompts.json."
        )
    return {mode: prompts[mode] for mode in PRESENCE_PENALTY}


class _PresencePenalty(LogitsProcessor):
    """vLLM's presence penalty: each token generated so far loses ``penalty`` once, however
    often it occurs. Prompt tokens do not count.
    """

    def __init__(self, penalty: float, prompt_length: int) -> None:
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_length :]
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, generated, True)
        return scores - self.penalty * seen.to(scores.dtype)


class Flux3PromptUpsampler(nn.Module):
    """BFL's FLUX 3 prompt upsampler, a Qwen3.5 VLM, with its processor and system prompts.

    Args:
        model: The Qwen3.5 model, on its device.
        processor: The model's processor, which applies the chat template and prepares images.
        system_prompts: The ``t2i`` and ``i2i`` system prompts.
    """

    def __init__(
        self, model: nn.Module, processor: ProcessorMixin, system_prompts: Dict[str, str]
    ) -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        self.system_prompts = system_prompts

    @classmethod
    def from_pretrained(cls, path: str, device: torch.device) -> "Flux3PromptUpsampler":
        """Load the BF16 model, its processor and its system prompts from a local directory."""
        # Its modeling imports flash-linear-attention, so only deployments that upsample pay it.
        from transformers import Qwen3_5ForConditionalGeneration

        system_prompts = load_system_prompts(path)
        processor = AutoProcessor.from_pretrained(path)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16)
        return cls(model.to(device).eval(), processor, system_prompts)

    @nvtx_range("upsample_prompt", color="blue")
    @torch.inference_mode()
    def upsample(
        self,
        prompt: str,
        images: Sequence[ReferenceInput] = (),
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> str:
        """The caption for ``prompt``, written from the edit's reference ``images`` if any, with
        one greedy generation of at most ``max_new_tokens`` tokens.

        The model's generation_config, read from the weights, supplies the EOS tokens.
        """
        mode = "i2i" if images else "t2i"
        # Content as lists of parts: processor chat templates in transformers < 5.8 need them.
        if images:
            content = [
                {"type": "image", "image": prepare_upsampler_reference(image, len(images))}
                for image in images
            ]
            content.append({"type": "text", "text": I2I_SCAFFOLD.format(instruction=prompt)})
        else:
            content = [{"type": "text", "text": prompt}]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompts[mode]}]},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        prompt_length = inputs["input_ids"].shape[1]
        if prompt_length > MAX_PROMPT_TOKENS:
            raise ValueError(
                f"FLUX 3 enhance_prompt takes at most {MAX_PROMPT_TOKENS} prompt tokens "
                f"(system prompt, references and request), got {prompt_length}."
            )
        inputs = inputs.to(self.model.device)
        logits_processor = None
        if PRESENCE_PENALTY[mode]:
            penalty = _PresencePenalty(PRESENCE_PENALTY[mode], prompt_length)
            logits_processor = LogitsProcessorList([penalty])
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=logits_processor,
        )
        new_tokens = generated[0, prompt_length:]
        caption = self.processor.decode(new_tokens, skip_special_tokens=True).strip()
        if not caption:
            raise RuntimeError("The FLUX 3 prompt upsampler returned an empty caption.")
        if len(new_tokens) >= max_new_tokens:
            logger.warning(
                f"The FLUX 3 prompt upsampler stopped at max_new_tokens={max_new_tokens}; "
                "the caption may be cut short."
            )
        return caption
