# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

from transformers.models.exaone4_5.configuration_exaone4_5 import (
    Exaone4_5_Config as HFExaone4_5Config,
)
from transformers.models.exaone4_5.configuration_exaone4_5 import Exaone4_5_VisionConfig

from tensorrt_llm.logger import logger


def _normalize_exaone4_5_mtp_layer_types(text_config: dict) -> None:
    """Remove MTP-only entries from the base decoder layer layout."""
    layer_types = text_config.get("layer_types")
    num_hidden_layers = text_config.get("num_hidden_layers")
    num_mtp_layers = text_config.get("_num_mtp_layers")
    num_nextn_predict_layers = text_config.get("num_nextn_predict_layers")

    if not (
        isinstance(layer_types, list)
        and isinstance(num_hidden_layers, int)
        and isinstance(num_mtp_layers, int)
        and num_mtp_layers > 0
        and num_mtp_layers == num_nextn_predict_layers
        and len(layer_types) == num_hidden_layers + num_mtp_layers
    ):
        return

    logger.warning(
        f"EXAONE 4.5 config includes {num_mtp_layers} trailing MTP layer type(s); "
        f"excluding them from the {num_hidden_layers}-layer base decoder layout."
    )
    text_config["layer_types"] = layer_types[:num_hidden_layers]


# AutoProcessor resolves configs through the native class name.
class Exaone4_5_Config(HFExaone4_5Config):
    """EXAONE 4.5 config that normalizes trailing MTP layer_types before validation."""

    def __post_init__(self, **kwargs) -> None:
        if isinstance(self.text_config, dict):
            self.text_config = copy.deepcopy(self.text_config)
            _normalize_exaone4_5_mtp_layer_types(self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = copy.deepcopy(self.vision_config)
        super().__post_init__(**kwargs)


Exaone4_5Config = Exaone4_5_Config

__all__ = [
    "Exaone4_5Config",
    "Exaone4_5_Config",
    "Exaone4_5_VisionConfig",
    "_normalize_exaone4_5_mtp_layer_types",
]
