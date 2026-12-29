# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from tensorrt_llm import logger
from tensorrt_llm.llmapi._name_registry import ParserSelection

# An empty, closed reasoning block, such as the "<think>\n\n</think>" that
# Qwen3-Reranker prefills, opens no reasoning. "\\n" is a newline escaped in a
# Jinja string literal.
_EMPTY_THINK_BLOCK = re.compile(r"<think>(?:\s|\\n)*</think>")

# A Jinja comment, which renders nothing.
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.DOTALL)

# DeepSeek types that 'auto' maps to "deepseek-r1" only when the model name
# contains "R1"; their other checkpoints cannot be detected.
DEEPSEEK_R1_ONLY_MODEL_TYPES = frozenset({"deepseek_v3", "deepseek_v32"})


@dataclass(frozen=True)
class AutoReasoningParserResult(ParserSelection):
    """Outcome of ``--reasoning_parser auto`` detection.

    Attributes:
        parser: The reasoning parser key to use, or None.
        no_parser_needed: True only when ``parser`` is None because the
            model's Qwen ChatML chat template shows that its replies carry no
            reasoning block. A None ``parser`` without this flag means
            detection could not pick a parser, and the caller should report
            it.
    """

    no_parser_needed: bool = False


def _select_default_chat_template(
        chat_template: Any,
        preferred_names: tuple[str, ...] = ("default", ),
) -> Optional[str]:
    """Return the template that a tokenizer applies for ``preferred_names``, if any.

    A ``chat_template`` entry is either a single template string or a list
    of ``{"name": ..., "template": ...}`` entries. Names in ``preferred_names``
    are tried in order (defaulting to ``("default",)``).
    """
    if isinstance(chat_template, str):
        return chat_template if chat_template.strip() else None
    if isinstance(chat_template, list):
        for preferred in preferred_names:
            for entry in chat_template:
                if (isinstance(entry, dict) and entry.get("name") == preferred
                        and isinstance(entry.get("template"), str)):
                    selected = _select_default_chat_template(
                        entry["template"], preferred_names)
                    if selected is not None:
                        return selected
    return None


def read_chat_template(
        model: str,
        *,
        preferred_names: tuple[str, ...] = ("default", ),
) -> Optional[str]:
    """Return the chat template of a local HF checkpoint, or None if absent.

    As in the ``transformers`` tokenizer, a standalone ``chat_template.jinja``
    takes priority over the ``chat_template`` entry of
    ``tokenizer_config.json``. ``chat_template.json``, which only the
    processor reads, is consulted last. Templates under
    ``additional_chat_templates/`` are not read, and a list of named templates
    without any entry in ``preferred_names`` counts as no template. Empty or
    whitespace-only templates and files that cannot be read or parsed are
    skipped, so detection falls through to the next source.
    """
    model_dir = Path(model)
    jinja_path = model_dir / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            template = _select_default_chat_template(
                jinja_path.read_text(encoding="utf-8"), preferred_names)
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("Cannot read '%s': %s", jinja_path, e)
            template = None
        if template is not None:
            return template

    for file_name in ("tokenizer_config.json", "chat_template.json"):
        path = model_dir / file_name
        if not path.is_file():
            continue
        try:
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("Cannot read '%s': %s", path, e)
            continue
        template = _select_default_chat_template(
            config.get("chat_template") if isinstance(config, dict) else None,
            preferred_names)
        if template is not None:
            return template

    return None


def _generation_prompt_source(chat_template: str) -> str:
    """Return the part of a chat template that writes the generation prompt.

    That is the text from the last ``add_generation_prompt`` outside Jinja
    comments to the end, so ``<think>`` tags that only re-render reasoning
    in past assistant turns are left out. A template that never reads
    ``add_generation_prompt`` (e.g. Qwen3-Reranker, which always ends with
    the assistant prefill) is returned whole, minus comments.
    """
    template = _JINJA_COMMENT.sub("", chat_template)
    start = template.rfind("add_generation_prompt")
    return template if start < 0 else template[start:]


def _resolve_qwen3_reasoning_parser(model: str) -> AutoReasoningParserResult:
    """Distinguish Qwen3 hybrid / forced-thinking / forced-non-thinking models.

    The Qwen3 family has three reasoning variants with different chat templates:
    - **Hybrid** (e.g. Qwen3-235B-A22B): the template contains an
      ``enable_thinking`` flag that lets users toggle ``<think>`` on/off.
      → use the ``"qwen3"`` reasoning parser.
    - **Forced-thinking** (e.g. Qwen3-235B-A22B-Thinking-2507): the template
      always injects ``<think>`` in the generation prompt without any toggle.
      → use the ``"deepseek-r1"`` parser (``reasoning_at_start=True``).
    - **Forced-non-thinking** (e.g. Qwen3-235B-A22B-Instruct-2507): the
      generation prompt is in the Qwen ChatML format (``<|im_start|>``) and
      injects no ``<think>``, or only an empty, closed ``<think></think>``
      block (e.g. Qwen3-Reranker). Unless the generation prompt closes such
      an empty block itself, the template must also write no non-empty
      ``<think>`` anywhere else.
      → no reasoning parser needed.

    Only a template that was actually read can establish the last case; a
    checkpoint without one falls back to the ``"qwen3"`` parser. Two other
    kinds of template without a toggle cannot be detected and return a None
    ``parser`` without ``no_parser_needed``: one whose generation prompt is
    in another chat format and opens no ``<think>`` (e.g.
    DeepSeek-R1-0528-Qwen3-8B), and a ChatML one that writes a non-empty
    ``<think>`` only outside a generation prompt that neither opens nor
    closes a ``<think>`` block, e.g. for the reasoning of past assistant
    turns. Both thinking and instruct checkpoints ship the latter template.
    """
    chat_template = read_chat_template(model)
    if chat_template is None:
        logger.warning(
            "Cannot read a chat template for Qwen3 model at '%s'. "
            "Defaulting to 'qwen3' reasoning parser. If this is a "
            "forced-thinking model (*-Thinking-*), use "
            "'--reasoning_parser deepseek-r1' instead.",
            model,
        )
        return AutoReasoningParserResult("qwen3")

    if "enable_thinking" in chat_template:
        # Hybrid model: has enable_thinking toggle.
        return AutoReasoningParserResult("qwen3")

    if "<think>" in _EMPTY_THINK_BLOCK.sub(
            "", _generation_prompt_source(chat_template)):
        # Forced-thinking model: always injects <think> tag.
        logger.info(
            "Detected forced-thinking Qwen3 model (no enable_thinking "
            "toggle, but <think> tag present in the generation prompt). "
            "Using 'deepseek-r1' reasoning parser.", )
        return AutoReasoningParserResult("deepseek-r1")

    if "<|im_start|>" not in _generation_prompt_source(chat_template):
        # Another chat format (e.g. DeepSeek tokens on a Qwen3 base) may
        # open reasoning in a way this check does not see.
        logger.warning(
            "The generation prompt of the chat template of Qwen3 model at "
            "'%s' is not in the Qwen ChatML (<|im_start|>) format and opens "
            "no <think> block, so it does not show whether the model emits "
            "reasoning. Specify a reasoning parser explicitly.",
            model,
        )
        return AutoReasoningParserResult(None)

    if (not _EMPTY_THINK_BLOCK.search(_generation_prompt_source(chat_template))
            and "<think>" in _EMPTY_THINK_BLOCK.sub(
                "", _JINJA_COMMENT.sub("", chat_template))):
        # Reasoning is written outside the generation prompt, which neither
        # opens nor closes a <think> block, so the model may still emit it.
        logger.warning(
            "The chat template of Qwen3 model at '%s' writes <think> blocks "
            "outside the generation prompt (e.g. the reasoning of past "
            "assistant turns), but its generation prompt neither opens nor "
            "closes one and it has no enable_thinking toggle, so it does not "
            "show whether the model emits reasoning. Specify the parser "
            "explicitly: '--reasoning_parser deepseek-r1' if the model's "
            "replies start with reasoning, or leave out --reasoning_parser "
            "if they do not.",
            model,
        )
        return AutoReasoningParserResult(None)

    # Forced-non-thinking model: no <think> tag, or only empty blocks.
    logger.info(
        "Detected forced-non-thinking Qwen3 model (the generation prompt "
        "opens no <think> block, and the template writes no reasoning "
        "elsewhere or the prompt closes an empty <think></think> block). No "
        "reasoning parser needed.", )
    return AutoReasoningParserResult(None, no_parser_needed=True)


def _r1_in_model_path(model: str) -> Optional[str]:
    """DeepSeek-V3 and V3.2 also have non-reasoning checkpoints."""
    return "deepseek-r1" if "r1" in Path(model).name.lower() else None
