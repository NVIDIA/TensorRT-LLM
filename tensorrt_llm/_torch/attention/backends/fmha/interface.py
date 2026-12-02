# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar, Hashable, Optional, final

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


class FmhaPhase(str, Enum):
    """Attention phase checked by a phased FMHA library."""

    CONTEXT = "context"
    GENERATION = "generation"


@dataclass(frozen=True)
class FmhaPrewarmConfig:
    """Resolved static inputs for optional FMHA module initialization."""

    dtype: torch.dtype
    kv_cache_dtype: DataType
    tokens_per_block: int
    extra_tokens_per_block: frozenset[int] = frozenset()
    context: bool = True
    generation: bool = True
    helix: bool = False


class Fmha(ABC):
    """Common runtime contract for TRT-LLM attention FMHA libraries."""

    supports_skip_correction: ClassVar[bool] = False
    supports_block_sparse_inputs: ClassVar[bool] = False
    supports_per_tensor_fp8: ClassVar[bool] = False
    supports_vc_attention: ClassVar[bool] = False
    supports_workspace_reclamation: bool = False
    supports_fp4_mla: ClassVar[bool] = False
    # Serves a generation call whose QK-norm / RoPE / KV-append prologue the attention module deferred to the
    # library (``AttentionForwardArgs.kv_append.fold``): the query input is then the raw QKV projection.
    supports_deferred_prologue: ClassVar[bool] = False
    supports_variable_window: ClassVar[bool] = False
    supports_custom_mask_data: ClassVar[bool] = False
    # Adds the per-sequence V mean of SageAttention V smoothing (``sage_attn_smooth_v``) back to the output.
    supports_sage_smooth_v: ClassVar[bool] = False
    # Field of the iteration-stats record that carries ``step_stats`` (None: the library keeps no
    # per-step counters).
    step_stats_field: ClassVar[Optional[str]] = None

    def __init__(self, attn: "TrtllmAttention"):
        self._attn_ref: weakref.ReferenceType["TrtllmAttention"] = weakref.ref(attn)

    @property
    def attn(self) -> "TrtllmAttention":
        attn = self._attn_ref()
        if attn is None:
            raise RuntimeError("The owning TrtllmAttention instance has been garbage collected.")
        return attn

    def can_prewarm(self, config: FmhaPrewarmConfig) -> bool:
        """Whether this layer can use the optional module built by ``prewarm``."""
        return False

    @staticmethod
    def prewarm() -> None:
        """Initialize a library-wide JIT module; libraries without one do nothing."""

    @classmethod
    @final
    def is_available(cls, attn: "TrtllmAttention") -> bool:
        """Return whether this library can serve the given attention layer.

        Check shared capabilities before the implementation's
        ``_is_available`` hook. Libraries declare their capabilities as class
        attributes and override only the hook for additional static checks.

        Evaluated once per ``FmhaManager`` construction, currently at the end
        of ``TrtllmAttention.update_quant_config()``. Conditions must depend
        only on state finalized before manager construction and invariant for
        its lifetime. Reading state that a model rewrites later, such as a
        remapped ``layer_idx``, silently leaves the library list stale because
        it is not revalidated. Request-varying conditions belong in
        ``is_supported`` instead.
        """
        if attn.skip_correction_threshold > 0.0 and not cls.supports_skip_correction:
            logger.debug(
                f"{cls.__name__} is unavailable: skip-correction is enabled and unsupported."
            )
            return False
        if getattr(attn, "uses_fp4_mla_attention", False) and not cls.supports_fp4_mla:
            return False
        return cls._is_available(attn)

    @classmethod
    def plan_step(cls, metadata: "TrtllmAttentionMetadata") -> None:
        """Per-step host planning, run from ``TrtllmAttentionMetadata.prepare`` for every enabled
        library that overrides it (``registry.step_planning_fmha_lib_classes``).

        It runs ahead of every forward of the step, so under CUDA graphs it precedes both capture
        and replay; device tables it refreshes must keep fixed addresses. A library that plans
        steps disables ``prepare_steady_decode_step``, and the plan state ``is_supported`` reads
        must be part of ``selection_cache_key``.
        """

    @classmethod
    @final
    def plans_steps(cls) -> bool:
        """Whether the library overrides ``plan_step``."""
        return cls.plan_step.__func__ is not Fmha.plan_step.__func__

    @classmethod
    def selection_cache_key(cls, metadata: "TrtllmAttentionMetadata") -> Hashable:
        """Per-step plan state ``is_supported`` depends on beyond the batch shape; part of the
        FMHA selection cache key of a layer that has the library (``FmhaManager``)."""
        return None

    @classmethod
    def step_stats(cls, kv_cache_manager: object) -> dict[str, int]:
        """Cumulative per-step counters of the steps attended on ``kv_cache_manager``'s cache,
        reported in the iteration-stats record field ``step_stats_field``."""
        raise NotImplementedError(f"{cls.__name__} keeps no per-step counters.")

    @classmethod
    def reset_step_stats(cls, kv_cache_manager: object) -> None:
        """Zero ``step_stats`` of ``kv_cache_manager`` (the executor calls it after warm-up)."""

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        """Check implementation-specific static restrictions after capability checks.

        Delegate to ``super()._is_available(attn)`` to reuse a parent hook;
        calling ``is_available`` here would re-enter the shared wrapper.
        """
        return True

    @final
    def is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        """Return whether this library supports the request or requested phase.

        Shared request capability checks belong here, before delegating to
        ``_is_supported``. Libraries override only that hook for their
        request-specific restrictions.

        Forward-varying selection conditions must be represented in
        ``FmhaManager._make_cache_key``. Conditions omitted from that key must
        remain invariant for the attention instance. Size-based conditions
        must also preserve the same result throughout each FMHA cache grid
        cell or add the relevant boundary to the grid's candidate list.
        """
        if (
            forward_args.sparse_runtime_params.block_sparse_inputs is not None
            and not self.supports_block_sparse_inputs
        ):
            logger.debug(f"{type(self).__name__} does not support block-sparse inputs.")
            return False
        if (
            getattr(forward_args, "qk_fp8_per_tensor", False)
            or getattr(forward_args, "v_fp8_per_tensor", False)
        ) and not self.supports_per_tensor_fp8:
            logger.debug(f"{type(self).__name__} does not support per-tensor FP8 recipes.")
            return False
        if (
            forward_args.kv_append is not None
            and forward_args.kv_append.fold is not None
            and not self.supports_deferred_prologue
        ):
            logger.debug(f"{type(self).__name__} does not run a deferred attention prologue.")
            return False
        if getattr(forward_args, "vc_attention", False) and not self.supports_vc_attention:
            logger.debug(f"{type(self).__name__} does not support VC-Attention.")
            return False
        has_custom_enum = forward_args.attention_mask == CustomAttentionMask.CUSTOM
        has_mask_data = getattr(forward_args, "attention_mask_data", None) is not None
        has_variable_window = (
            forward_args.variable_window_token_starts is not None
            or forward_args.variable_window_token_ends is not None
        )
        if has_custom_enum or has_mask_data or has_variable_window:
            has_context_rows = (
                getattr(metadata, "num_contexts", 0) > 0
                and getattr(forward_args, "attention_input_type", AttentionInputType.mixed)
                != AttentionInputType.generation_only
            )
            if has_custom_enum and not has_context_rows:
                logger.debug(
                    f"{type(self).__name__} does not support decode-only custom attention masks."
                )
                return False
            if (
                has_mask_data
                and not self.supports_custom_mask_data
                and (not has_context_rows or phase != FmhaPhase.GENERATION)
            ):
                logger.debug(
                    f"{type(self).__name__} does not support explicit attention_mask_data."
                )
                return False
            if has_variable_window:
                if not has_context_rows:
                    logger.debug(
                        f"{type(self).__name__} does not support decode-only variable-window attention."
                    )
                    return False
                if phase != FmhaPhase.GENERATION and not self.supports_variable_window:
                    logger.debug(
                        f"{type(self).__name__} does not support variable-window attention."
                    )
                    return False
        if forward_args.sage_attn_smooth_v and not self.supports_sage_smooth_v:
            logger.debug(f"{type(self).__name__} does not support SageAttention V smoothing.")
            return False
        return self._is_supported(q, k, v, metadata, forward_args, phase=phase)

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        """Check implementation-specific request restrictions after capability checks.

        Delegate to ``super()._is_supported(...)`` to reuse a parent hook;
        calling ``is_supported`` here would re-enter the shared wrapper.
        """
        return True

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        raise NotImplementedError
