# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Effective local metadata sources, separate from the public served-model name."""

from pathlib import Path
from typing import Any


def model_source(llm: Any) -> dict[str, str | int]:
    """Describe files actually selected by the loaded engine, without downloading.

    Resolved snapshot directories retain pinned revisions. These paths must be
    visible to the consumer; file delivery belongs to a separate protocol.
    In-memory tokenizers without a reproducible directory require an explicit
    consumer override rather than a guessed Hugging Face repository.
    """
    result: dict[str, str | int] = {"version": 1}
    model_dir = getattr(llm, "_hf_model_dir", None)
    if model_dir is None:
        model_dir = getattr(llm.args, "model", None)
    if not isinstance(model_dir, (str, Path)) or not Path(model_dir).is_dir():
        result["unavailable_reason"] = "The engine has no resolved local model metadata directory"
        return result

    tokenizer = getattr(llm, "tokenizer", None)
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    tokenizer_dir = getattr(llm, "_tokenizer_dir", None)
    if tokenizer_dir is None:
        tokenizer_dir = getattr(tokenizer, "name_or_path", None)
        commit = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
        if (
            isinstance(tokenizer_dir, str)
            and isinstance(commit, str)
            and not Path(tokenizer_dir).is_dir()
        ):
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(tokenizer_dir, "tokenizer_config.json", revision=commit)
            if isinstance(cached, str):
                tokenizer_dir = Path(cached).parent
        # A separately pinned tokenizer must never silently use the model's
        # snapshot. A local name_or_path or _tokenizer_dir is already resolved.
        if tokenizer_dir == getattr(llm.args, "model", None) and not getattr(
            llm.args, "tokenizer_revision", None
        ):
            tokenizer_dir = model_dir
    if not isinstance(tokenizer_dir, (str, Path)) or not Path(tokenizer_dir).is_dir():
        result["unavailable_reason"] = (
            "The loaded tokenizer has no resolved local metadata directory"
        )
        return result

    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        # A single template is unambiguous. Do not collapse conditional tool/RAG
        # templates into one default and silently change prompt formatting.
        if len(template) != 1:
            result["unavailable_reason"] = "The loaded tokenizer has multiple named chat templates"
            return result
        template = next(iter(template.values()))
    result.update(
        model_path=str(Path(model_dir).resolve()),
        tokenizer_path=str(Path(tokenizer_dir).resolve()),
    )
    if isinstance(template, str):
        result["chat_template"] = template
    return result
