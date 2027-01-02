# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serving support for Qwen3 Matryoshka embeddings."""

from typing import TYPE_CHECKING

from tensorrt_llm.serve.serving_extensions import ServingExtension, register_serving_extension

if TYPE_CHECKING:
    from transformers import PretrainedConfig


@register_serving_extension(model_types=("qwen3",))
class Qwen3EmbeddingExtension(ServingExtension):
    def validate_embedding_dimensions(
        self, dimensions: int, config: "PretrainedConfig | None"
    ) -> None:
        """Accept supported dimensions only for the text-embedding architecture."""
        if config is None or "Qwen3ForTextEmbedding" not in (config.architectures or []):
            return super().validate_embedding_dimensions(dimensions, config)
        if not 32 <= dimensions <= config.hidden_size:
            raise ValueError(
                f"`dimensions` must be between 32 and {config.hidden_size} for this model."
            )
