# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decoder layer count a checkpoint states, for targets that pin it at build time.

A tool that builds only the first layers (the layer-wise benchmark) lowers ``num_hidden_layers``
and records the checkpoint's count under ``ORIGINAL_NUM_LAYERS_ATTR``; a pin compares that.
"""

from typing import Any, Optional

ORIGINAL_NUM_LAYERS_ATTR = "_original_num_hidden_layers"


def checkpoint_num_hidden_layers(config: Any) -> Optional[int]:
    """The checkpoint's ``num_hidden_layers``, also when a prefix of the layers is built."""
    return getattr(config, ORIGINAL_NUM_LAYERS_ATTR, getattr(config, "num_hidden_layers", None))
