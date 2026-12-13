# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1's composite config and its sparse-attention text config."""

from typing import Optional

from .kimi_k3 import KimiK3Config, KimiK3VisionConfig
from .kimi_linear import KimiLinearConfig


class KimiK31TextConfig(KimiLinearConfig):
    """Kimi linear attention with a DSA indexer on the checkpoint's MLA layers."""

    def __init__(self, dsa_config=None, kda_fp32_gate_params=True, **kwargs):
        if dsa_config is not None:
            assert dsa_config["dsa_layers"] is not None
            # The reference defaults to an RMSNorm key norm; only LayerNorm is implemented.
            k_norm_type = dsa_config.get("index_k_norm_type", "rmsnorm")
            if k_norm_type != "layernorm":
                raise NotImplementedError(
                    f"dsa_config.index_k_norm_type={k_norm_type!r} is not supported; "
                    "the DSA indexer key norm is a LayerNorm."
                )
        self.dsa_config = dsa_config
        self.kda_fp32_gate_params = kda_fp32_gate_params

        super().__init__(**kwargs)

    def is_dsa_layer(self, layer_idx: int) -> bool:
        """0-indexed layer check; ``dsa_layers`` is 1-indexed."""
        return self.dsa_config is not None and (layer_idx + 1) in self.dsa_config["dsa_layers"]

    def _dsa_value(self, name: str, default=None):
        if self.dsa_config is None:
            return default
        return self.dsa_config.get(name, default)

    @property
    def index_n_heads(self) -> Optional[int]:
        return self._dsa_value("index_num_heads")

    @property
    def index_head_dim(self) -> Optional[int]:
        return self._dsa_value("index_head_dim")

    @property
    def index_topk(self) -> Optional[int]:
        return self._dsa_value("index_topk")

    @property
    def index_rope_dim(self) -> Optional[int]:
        return self._dsa_value("index_rope_dim")

    @property
    def index_k_norm_eps(self) -> Optional[float]:
        # The indexer key LayerNorm uses the model's norm epsilon.
        return None if self.dsa_config is None else self.rms_norm_eps

    @property
    def index_topk_freq(self) -> int:
        return self._dsa_value("index_topk_freq", 1)

    @property
    def index_skip_topk_offset(self) -> int:
        return self._dsa_value("index_skip_topk_offset", 2)


KimiK31VisionConfig = KimiK3VisionConfig


class KimiK31Config(KimiK3Config):
    """The composite model retains its vision and text config on language-only servers."""

    model_type = "kimi_k31"

    def __init__(self, text_config: dict | KimiLinearConfig | None = None, **kwargs) -> None:
        if (
            isinstance(text_config, KimiLinearConfig)
            and not isinstance(text_config, KimiK31TextConfig)
            and getattr(text_config, "dsa_config", None) is not None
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
    def from_dict(cls, config_dict, **kwargs):
        # The same multimodal wrapper serves both complete and language-only checkpoints.
        return super().from_dict(
            {**config_dict, "architectures": ["KimiK31ForConditionalGeneration"]}, **kwargs
        )

    @property
    def dsa_indexer_config(self) -> Optional[KimiK31TextConfig]:
        """The config that carries the DSA indexer fields (the text config), or None without a ``dsa_config``.

        The engine builds the sparse-attention config from it before any target is routed.
        """
        text_config = self.text_config
        return text_config if getattr(text_config, "dsa_config", None) is not None else None
