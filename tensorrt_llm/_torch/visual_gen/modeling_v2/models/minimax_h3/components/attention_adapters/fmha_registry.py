# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FMHA provider registry probe shared by H3's TRTLLM attention adapters."""

from __future__ import annotations

from types import SimpleNamespace


class H3FmhaRegistry:
    """Check FMHA provider selection and availability for H3 attention."""

    def __init__(self) -> None:
        from tensorrt_llm._torch.attention.backends.fmha.registry import (
            FMHA_LIB_GROUPS,
            FMHA_LIBS,
            dense_prims_ts_requested,
            get_enabled_fmha_lib_classes,
        )

        enabled = get_enabled_fmha_lib_classes()
        self._enabled = enabled
        self._available: dict[str, bool] = {}
        self.fallback_enabled = any(
            FMHA_LIBS[name] in enabled for name in FMHA_LIB_GROUPS["fallback"]
        )
        self.prims_ts_explicitly_enabled = (
            FMHA_LIBS["prims_ts"] in enabled and dense_prims_ts_requested()
        )

    def has(self, name: str) -> bool:
        if name not in self._available:
            from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS

            layer = SimpleNamespace(is_mla_enable=False, skip_correction_threshold=0.0)
            provider = FMHA_LIBS[name]
            self._available[name] = provider in self._enabled and provider.is_available(layer)
        return self._available[name]
