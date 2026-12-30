# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1's composite config and its sparse-attention text config.

The text config keeps the ``kimi_linear`` model type so the engine selects the
Kimi KDA hybrid cache manager.
"""

from __future__ import annotations

from typing import Any

from .kimi_k3 import KimiK3Config
from .kimi_linear import KimiLinearConfig

_INDEXER_SOURCES = {
    "index_n_heads": "dsa_config.index_num_heads",
    "index_head_dim": "dsa_config.index_head_dim",
    "index_topk": "dsa_config.index_topk",
    "index_rope_dim": "dsa_config.index_rope_dim",
    "index_k_norm_eps": "rms_norm_eps",
}


class KimiK31TextConfig(KimiLinearConfig):
    """Kimi linear attention with a DSA indexer on each MLA layer.

    Args:
        dsa_config: Checkpoint indexer settings, including the one-based
            ``dsa_layers`` and the key normalization type. Omit to disable DSA.
        **kwargs: Text model settings passed to ``KimiLinearConfig``.
    """

    def __init__(self, dsa_config: dict | None = None, **kwargs: Any) -> None:
        if dsa_config is not None:
            if dsa_config.get("dsa_layers") is None:
                raise ValueError("dsa_config.dsa_layers must list the one-based DSA layer numbers")
            # The reference defaults to an RMSNorm key norm; only LayerNorm is implemented.
            k_norm_type = dsa_config.get("index_k_norm_type", "rmsnorm")
            if k_norm_type != "layernorm":
                raise NotImplementedError(
                    f"dsa_config.index_k_norm_type={k_norm_type!r} is not supported; "
                    "the DSA indexer key norm is a LayerNorm."
                )
        self.dsa_config = dsa_config
        super().__init__(**kwargs)

    def __setattr__(self, name: str, value: object) -> None:
        # model_kwargs can update the text config after construction.
        if name in _INDEXER_SOURCES:
            raise ValueError(f"{name} is read-only. Set {_INDEXER_SOURCES[name]} instead.")
        super().__setattr__(name, value)

    def is_dsa_layer(self, layer_idx: int) -> bool:
        """0-indexed layer check; ``dsa_layers`` is 1-indexed."""
        return self.dsa_config is not None and (layer_idx + 1) in self.dsa_config["dsa_layers"]

    def _dsa_value(self, name: str) -> int | None:
        if self.dsa_config is None:
            return None
        return self.dsa_config.get(name)

    @property
    def index_n_heads(self) -> int | None:
        return self._dsa_value("index_num_heads")

    @property
    def index_head_dim(self) -> int | None:
        return self._dsa_value("index_head_dim")

    @property
    def index_topk(self) -> int | None:
        return self._dsa_value("index_topk")

    @property
    def index_rope_dim(self) -> int | None:
        return self._dsa_value("index_rope_dim")

    @property
    def index_k_norm_eps(self) -> float | None:
        # The indexer key LayerNorm uses the model's norm epsilon.
        return None if self.dsa_config is None else self.rms_norm_eps


class KimiK31Config(KimiK3Config):
    """The composite model retains its vision and text config on language-only servers.

    Args:
        text_config: Checkpoint dictionary or prebuilt Kimi linear config. Both
            are normalized to ``KimiK31TextConfig``, including when DSA is absent.
        **kwargs: Composite model settings passed to ``KimiK3Config``.
    """

    model_type = "kimi_k31"

    def __init__(self, text_config: dict | KimiLinearConfig | None = None, **kwargs: Any) -> None:
        if isinstance(text_config, KimiLinearConfig) and not isinstance(
            text_config, KimiK31TextConfig
        ):
            text_config = text_config.to_dict()
        if isinstance(text_config, dict):
            text_config = KimiK31TextConfig(**text_config)
        super().__init__(text_config=text_config, **kwargs)
        # K3.1 targets repoint model_config.pretrained_config at text_config after construction;
        # name the KDA text architecture when the checkpoint omits it so the recurrent-state
        # declaration and V2 manager lookup still resolve.
        if self.text_config is not None and not getattr(self.text_config, "architectures", None):
            self.text_config.architectures = ["KimiLinearForCausalLM"]

    @classmethod
    def from_dict(
        cls, config_dict: dict, **kwargs: Any
    ) -> KimiK31Config | tuple[KimiK31Config, dict]:
        # The same multimodal wrapper serves both complete and language-only checkpoints.
        return super().from_dict(
            {**config_dict, "architectures": ["KimiK31ForConditionalGeneration"]}, **kwargs
        )
