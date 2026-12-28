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
    inner = getattr(tokenizer, "tokenizer", None)
    return tokenizer if inner is None else inner


def hub_tokenizer_dir(tokenizer: object) -> Path | None:
    """Return the exact snapshot and subfolder used by a cached Hub adapter."""
    directory = getattr(tokenizer, "hub_tokenizer_dir", None)
    return directory if isinstance(directory, Path) else None
