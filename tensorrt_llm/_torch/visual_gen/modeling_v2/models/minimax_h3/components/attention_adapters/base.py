# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared contract, padding delivery enum, and base class for H3 catalog attention adapters."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Protocol

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from .runtime import H3AttentionRuntime

_BROADCAST_INPUTS = frozenset({"timestep", "discard_padded_queries", "step_context", "token_tags"})


@dataclass(frozen=True, slots=True)
class H3StepContext:
    """Immutable per-step denoising metadata passed explicitly through ``forward()``.

    Attributes:
        denoise_step: Active ``(step_index, num_steps)`` pair within the denoising loop,
            or ``None`` outside a denoising schedule.
        attention_quant_ignored: Whether quantized attention should route to its unquantized
            counterpart for this call (``quant_attention_config.ignore_steps``).
    """

    denoise_step: tuple[int, int] | None = None
    attention_quant_ignored: bool = False

    def __post_init__(self) -> None:
        if self.denoise_step is not None:
            step, num_steps = self.denoise_step
            if (
                type(step) is not int
                or type(num_steps) is not int
                or num_steps <= 0
                or not 0 <= step < num_steps
            ):
                raise ValueError(
                    "denoise_step must be an integer (step, num_steps) pair with "
                    f"0 <= step < num_steps, got {self.denoise_step!r}."
                )


class H3PaddingDelivery(str, Enum):
    """How H3's sequence sharder delivers padded-row boundaries to an attention adapter."""

    NONE = "none"
    MASK = "mask"
    HOST_PREFIX = "host_prefix"


class H3AttentionAdapter(Protocol):
    """Contract shared by MiniMax-H3's per-catalog-entry attention adapters."""

    heads_first: bool
    accepted_inputs: frozenset[str]
    padded_config_description: str | None

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool: ...

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding: ...

    @classmethod
    def padding_delivery(cls, attention_config: AttentionConfig) -> H3PaddingDelivery: ...

    @staticmethod
    def check_device_support(device: torch.device | str) -> None: ...

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
        runtime: H3AttentionRuntime | None = None,
    ) -> H3AttentionAdapter: ...

    def support_fused_qkv(self) -> bool: ...

    # Concrete adapters declare only the explicit keyword parameters in accepted_inputs.
    forward: Callable[..., torch.Tensor]


class H3AdapterBase:
    """Shared layout, capability defaults, and geometry for H3 attention adapters."""

    heads_first: ClassVar[bool] = False
    accepted_inputs: ClassVar[frozenset[str]] = frozenset()
    padded_config_description: ClassVar[str | None] = None

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.NONE

    @classmethod
    def padding_delivery(cls, attention_config: AttentionConfig) -> H3PaddingDelivery:
        if cls.key_padding(attention_config) is KeyPadding.NONE:
            return H3PaddingDelivery.NONE
        return H3PaddingDelivery.MASK

    @staticmethod
    def check_device_support(device: torch.device | str) -> None:
        del device

    def __init__(self, *, num_heads: int, head_dim: int) -> None:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

    def support_fused_qkv(self) -> bool:
        return False


def filter_adapter_inputs(
    adapter: object,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """Validate optional layer inputs against ``adapter.accepted_inputs`` and drop unused ones.

    Active (non-``None``) inputs not declared in ``adapter.accepted_inputs`` raise ``ValueError``,
    except layer-broadcast context (``timestep``, ``discard_padded_queries``, ``step_context``,
    and ``token_tags``), which is omitted for adapters that do not consume it.
    """
    accepted = getattr(adapter, "accepted_inputs", None)
    if accepted is None:
        return dict(inputs)
    filtered: dict[str, Any] = {}
    for name, value in inputs.items():
        if value is None:
            continue
        if name in accepted:
            filtered[name] = value
        elif name in _BROADCAST_INPUTS:
            continue
        else:
            raise ValueError(
                f"{type(adapter).__name__} does not accept input {name!r} "
                f"(accepted: {sorted(accepted)})."
            )
    return filtered
