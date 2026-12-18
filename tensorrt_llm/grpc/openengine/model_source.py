# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Effective local metadata sources, separate from the public served-model name."""

from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizerBase

from tensorrt_llm.tokenizer import TransformersTokenizer


def model_source(llm: Any) -> dict[str, str | int]:
    """Describe files actually selected by the loaded engine, without downloading.

    Resolved snapshot directories retain pinned revisions. These paths must be
    visible to the consumer; file delivery belongs to a separate protocol.
    In-memory tokenizers without a reproducible directory require an explicit
    consumer override rather than a guessed Hugging Face repository.
    """
    result: dict[str, str | int] = {"version": 1}
    if getattr(llm, "_caller_supplied_tokenizer", False):
        result["unavailable_reason"] = (
            "Caller-supplied tokenizer objects require an explicit consumer metadata source"
        )
        return result
    model_dir = getattr(llm, "_hf_model_dir", None)
    if model_dir is None:
        model_dir = getattr(llm.args, "model", None)
    if not isinstance(model_dir, (str, Path)) or not Path(model_dir).is_dir():
        result["unavailable_reason"] = "The engine has no resolved local model metadata directory"
        return result

    loaded = getattr(llm, "tokenizer", None)
    if not isinstance(loaded, TransformersTokenizer) or any(
        getattr(getattr(loaded, method), "__func__", None)
        is not getattr(TransformersTokenizer, method)
        for method in ("apply_chat_template", "get_chat_template")
    ):
        result["unavailable_reason"] = "The loaded tokenizer uses custom prompt formatting"
        return result
    tokenizer = loaded.tokenizer
    if any(
        getattr(getattr(tokenizer, method, None), "__func__", None)
        is not getattr(PreTrainedTokenizerBase, method)
        for method in ("apply_chat_template", "get_chat_template")
    ):
        result["unavailable_reason"] = "The loaded tokenizer uses custom prompt formatting"
        return result

    # Input processors can replace the configured tokenizer. Read provenance
    # from the effective object, never from an earlier LLM configuration.
    tokenizer_dir = loaded._verified_metadata_path()
    if (
        not isinstance(tokenizer_dir, (str, Path))
        or not tokenizer_dir
        or not Path(tokenizer_dir).is_dir()
    ):
        result["unavailable_reason"] = (
            "The loaded tokenizer has no verified, unchanged file-based metadata source"
        )
        return result

    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        # Conditional templates cannot be represented by one default string.
        if len(template) != 1:
            result["unavailable_reason"] = "The loaded tokenizer has multiple named chat templates"
            return result
        if "default" not in template:
            result["unavailable_reason"] = "The loaded tokenizer has no default chat template"
            return result
        template = template["default"]
    result.update(
        model_path=str(Path(model_dir).resolve()),
        tokenizer_path=str(Path(tokenizer_dir).resolve()),
    )
    if isinstance(template, str):
        result["chat_template"] = template
    return result
