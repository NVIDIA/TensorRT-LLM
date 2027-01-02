# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs and observations for multimodal preprocessor cache tests."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image

from tensorrt_llm.inputs.media_io import ImageMediaIO
from tensorrt_llm.inputs.mm_preprocessor_cache import MMPreprocessorCache, split_batched_mm_fields


def _png(seed: int, height: int | None = None, width: int = 4) -> bytes:
    # Use three small sizes unless the processor needs a specific shape.
    shape = (height if height is not None else 2 + 2 * (seed % 3), width, 3)
    pixels = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


def _loaded(seed: int, height: int | None = None, width: int = 4, *, format: str = "pil") -> object:
    """Return the decoded image and its source digest."""
    return ImageMediaIO(format=format).sourced().load_bytes(_png(seed, height, width))


def _plain(value: object) -> object:
    """Represent each host tensor by its dtype, shape and exact bytes."""
    if isinstance(value, torch.Tensor):
        data = (
            value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            if value.device.type == "cpu"
            else str(value.device)
        )
        return str(value.dtype), tuple(value.shape), data
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _fetch(cache: MMPreprocessorCache, names: str) -> None:
    """Fetch one eight-byte image for each letter."""
    cache.memo(None, "image", list(names))(
        None,
        lambda indices: {"pixels": torch.zeros(len(indices), 8, dtype=torch.uint8)},
        split_batched_mm_fields,
    )
