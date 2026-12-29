# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read tokenizer settings without importing model implementations."""

from pathlib import Path
from typing import Any


def tokenizer_backend(tokenizer: Any) -> Any:
    """Return the backend that encodes text and owns the special token IDs."""
    if getattr(tokenizer, "is_hub_tokenizer", False) is True:
        # The Hub adapter keeps raw Tekken in .tokenizer for byte streaming and grammar.
        return tokenizer.transformers_tokenizer
    if getattr(tokenizer, "backend", None) == "mistral_common":
        return tokenizer
    inner = getattr(tokenizer, "tokenizer", None)
    return tokenizer if inner is None else inner


def tokenizer_metadata_source(tokenizer: Any) -> Any:
    """Read special IDs from the local Mistral adapter or the active HF backend."""
    if getattr(tokenizer, "is_hub_tokenizer", None) is False:
        return tokenizer
    return tokenizer_backend(tokenizer)


def tekken_file(tokenizer: object) -> Path | None:
    """Return the vocabulary file selected by a loaded Tekken backend."""
    backend = getattr(tokenizer, "transformers_tokenizer", None)
    if backend is None:
        backend = tokenizer_backend(tokenizer)
    path = getattr(backend, "_tokenizer_path", None)
    if isinstance(path, Path) and getattr(backend, "_tokenizer_type", None) == "tekken":
        return path
    return None


def native_tokenizer_dir(tokenizer: object) -> Path | None:
    """Prefer the loaded tokenizer's local directory, including its Hub subfolder."""
    directory = getattr(tokenizer, "hub_tokenizer_dir", None)
    if isinstance(directory, Path):
        return directory
    path = tekken_file(tokenizer)
    return path.parent if path is not None else None
