# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for resolving model configuration metadata."""

from typing import Any


def resolve_top_level_model_type(model_config: Any) -> str:
    """Return the top-level registry model type for a loaded config.

    Composite configs can delegate the instance attribute to ``text_config``.
    The class attribute retains the top-level AutoConfig/registry key.
    """
    if getattr(model_config, "media_config", None):
        media_model_type = getattr(type(model_config), "media_model_type", None) or getattr(
            model_config, "media_model_type", None
        )
        if isinstance(media_model_type, str) and media_model_type:
            return media_model_type
    model_type = getattr(type(model_config), "model_type", None) or getattr(
        model_config, "model_type", ""
    )
    return model_type if isinstance(model_type, str) else ""
