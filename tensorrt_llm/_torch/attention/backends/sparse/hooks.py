# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Module and backend hooks for sparse attention algorithms.

Algorithms register typed module adapters from
``sparse/<algorithm>/module.py``. Backend prediction hooks use the backend
subclass directly.
"""

from abc import ABC, abstractmethod
from importlib import import_module
from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

from .params import SparseRuntimeParams
from .skip_softmax import SkipSoftmaxParams

if TYPE_CHECKING:
    import torch

    from ....distributed import AllReduceParams
    from ...attention import Attention
    from ...mla import MLA
    from ..interface import AttentionForwardArgs, AttentionMask, AttentionMetadata
    from ..trtllm import TrtllmAttention

__all__ = [
    "AttentionSparseHooks",
    "MLASparseHooks",
    "get_sparse_attention_hooks",
    "get_sparse_mla_hooks",
    "has_sparse_mla_hooks",
    "prepare_sparse_runtime_params",
    "register_attention_sparse_hooks",
    "register_mla_sparse_hooks",
]


class MLASparseHooks(ABC):
    """Typed module-layer adapter for a sparse MLA algorithm."""

    mqa_rope_append = True
    need_absorption = True
    need_dense_mha = True
    need_default_o_proj = True

    @abstractmethod
    def initialize(self, mla: "MLA") -> None:
        """Initialize algorithm-specific MLA state."""

    def get_mqa_aux_stream(self, mla: "MLA") -> Optional["torch.cuda.Stream"]:
        """Return the auxiliary stream used to initialize the MQA backend."""
        return mla.aux_stream

    def create_weights(self, mla: "MLA") -> None:
        """Create algorithm-specific weights."""

    def transform_weights(self, mla: "MLA") -> None:
        """Transform algorithm-specific weights."""

    def prepare_outputs(
        self,
        mla: "MLA",
        hidden_states: "torch.Tensor",
        attn_metadata: "AttentionMetadata",
    ) -> Optional[list["torch.Tensor"]]:
        """Return algorithm-specific outputs, or ``None`` for the default."""
        return None

    @abstractmethod
    def forward(
        self,
        mla: "MLA",
        position_ids: Optional["torch.Tensor"],
        hidden_states: "torch.Tensor",
        attn_metadata: "AttentionMetadata",
        attn_output: list["torch.Tensor"],
    ) -> None:
        """Run the sparse MLA forward implementation."""

    def forward_custom_op(
        self,
        mla: "MLA",
        hidden_states: "torch.Tensor",
        position_ids: Optional["torch.Tensor"],
        attn_output: list["torch.Tensor"],
        latent_cache_gen: Optional["torch.Tensor"],
    ) -> bool:
        """Run a custom-op override and return whether handled."""
        return False

    def project_output(
        self,
        mla: "MLA",
        attn_output: list["torch.Tensor"],
        position_ids: Optional["torch.Tensor"],
        attn_metadata: "AttentionMetadata",
        all_reduce_params: Optional["AllReduceParams"],
    ) -> Optional["torch.Tensor"]:
        """Return an algorithm-specific projection, or ``None`` for the default."""
        return None


class AttentionSparseHooks:
    """Typed module-layer adapter for a sparse Attention algorithm."""

    def initialize(self, attention: "Attention") -> None:
        """Initialize algorithm-specific Attention state."""

    def forward(
        self,
        attention: "Attention",
        q: "torch.Tensor",
        k: Optional["torch.Tensor"],
        v: Optional["torch.Tensor"],
        attn_metadata: "AttentionMetadata",
        attention_mask: "AttentionMask",
        attention_window_size: Optional[int],
        attention_mask_data: Optional["torch.Tensor"],
        mrope_config: Optional[dict[str, object]],
        attention_sinks: Optional["torch.Tensor"],
        relative_attention_bias: Optional["torch.Tensor"],
        relative_attention_max_distance: int,
        has_lora: bool,
        output_gate: Optional["torch.Tensor"],
        **kwargs: object,
    ) -> Optional["torch.Tensor | tuple[torch.Tensor, torch.Tensor]"]:
        """Return an algorithm-specific forward result, or ``None`` for the default.

        A hook that returns a result owns ``output_gate`` and must apply it.
        """
        return None

    def project_output(
        self,
        attention: "Attention",
        attn_output: "torch.Tensor",
        attn_metadata: "AttentionMetadata",
        all_reduce_params: Optional["AllReduceParams"],
        lora_params: Optional[dict[str, object]],
    ) -> Optional["torch.Tensor"]:
        """Return an algorithm-specific projection, or ``None`` for the default."""
        return None


_MLA_HOOK_MODULE_PATHS = {
    "dsa": ".dsa.module",
    "deepseek_v4": ".deepseek_v4.module",
}
_ATTENTION_HOOK_MODULE_PATHS = {
    "qsa": ".qsa.module",
    "rocket": ".rocket.module",
}
_MLA_HOOKS: dict[str, type[MLASparseHooks]] = {}
_ATTENTION_HOOKS: dict[str, type[AttentionSparseHooks]] = {}


def register_mla_sparse_hooks(algorithm: str, hooks: type[MLASparseHooks]) -> None:
    """Register the typed MLA adapter for ``algorithm``."""
    if algorithm in _MLA_HOOKS:
        raise ValueError(f"MLA sparse hooks are already registered for {algorithm!r}")
    _MLA_HOOKS[algorithm] = hooks


def register_attention_sparse_hooks(algorithm: str, hooks: type[AttentionSparseHooks]) -> None:
    """Register the typed Attention adapter for ``algorithm``."""
    if algorithm in _ATTENTION_HOOKS:
        raise ValueError(f"Attention sparse hooks are already registered for {algorithm!r}")
    _ATTENTION_HOOKS[algorithm] = hooks


def has_sparse_mla_hooks(algorithm: Optional[str]) -> bool:
    """Whether an algorithm selects an MLA adapter rather than the dense path."""
    return algorithm in _MLA_HOOKS or algorithm in _MLA_HOOK_MODULE_PATHS


def _get_sparse_mla_hooks_for_algorithm(
    algorithm: str,
) -> Optional[type[MLASparseHooks]]:
    hooks = _MLA_HOOKS.get(algorithm)
    if hooks is not None:
        return hooks

    module_name = _MLA_HOOK_MODULE_PATHS.get(algorithm)
    if module_name is None:
        return None
    import_module(module_name, package=__package__)
    hooks = _MLA_HOOKS.get(algorithm)
    if hooks is None:
        raise RuntimeError(f"{module_name} did not register MLA sparse hooks for {algorithm!r}")
    return hooks


def get_sparse_mla_hooks(mla: "MLA") -> Optional[MLASparseHooks]:
    """Return the MLA adapter selected by ``mla.sparse_params``."""
    algorithm = getattr(getattr(mla, "sparse_params", None), "algorithm", None)
    if algorithm is None:
        return None
    hooks = _get_sparse_mla_hooks_for_algorithm(algorithm)
    return None if hooks is None else hooks()


def _get_sparse_attention_hooks_for_algorithm(
    algorithm: str,
) -> Optional[type[AttentionSparseHooks]]:
    hooks = _ATTENTION_HOOKS.get(algorithm)
    if hooks is not None:
        return hooks

    module_name = _ATTENTION_HOOK_MODULE_PATHS.get(algorithm)
    if module_name is None:
        return None
    import_module(module_name, package=__package__)
    hooks = _ATTENTION_HOOKS.get(algorithm)
    if hooks is None:
        raise RuntimeError(
            f"{module_name} did not register Attention sparse hooks for {algorithm!r}"
        )
    return hooks


def get_sparse_attention_hooks(attention: "Attention") -> Optional[AttentionSparseHooks]:
    """Return the Attention adapter selected by ``attention.sparse_params``."""
    algorithm = getattr(getattr(attention, "sparse_params", None), "algorithm", None)
    if algorithm is None:
        return None
    hooks = _get_sparse_attention_hooks_for_algorithm(algorithm)
    return None if hooks is None else hooks()


@runtime_checkable
class _IndexedSparseParams(Protocol):
    @property
    def indices_block_size(self) -> int: ...


def prepare_sparse_runtime_params(
    backend: "TrtllmAttention",
    q: "torch.Tensor",
    k: Optional["torch.Tensor"],
    v: Optional["torch.Tensor"],
    metadata: "AttentionMetadata",
    forward_args: "AttentionForwardArgs",
) -> "SparseRuntimeParams":
    """Predict all sparse inputs for one attention call.

    Runs the ``sparse_kv_predict``, ``sparse_attn_predict`` and
    ``block_sparse_attn_predict`` hooks once each. When ``SkipSoftmax`` is not
    active and all predicted inputs and ``indices_block_size`` match
    ``forward_args.sparse_runtime_params``, returns that carrier directly;
    otherwise returns a new ``SparseRuntimeParams`` carrying over non-hook
    fields (such as ``aux_kv_cache_pool_ptr``) and applying the ``SkipSoftmax``
    threshold schedule last. Treat the returned carrier as borrowed: callers
    that need to reassign fields while preserving the original values must copy
    it first with ``dataclasses.replace(result)``.
    """
    kv_indices, kv_offsets = backend.sparse_kv_predict(q, k, metadata, forward_args)
    attn_indices, attn_offsets = backend.sparse_attn_predict(q, k, metadata, forward_args)
    block_sparse_inputs = backend.block_sparse_attn_predict(q, k, v, metadata, forward_args)
    has_attn_indices = attn_indices is not None or attn_offsets is not None
    sparse_params = backend.sparse_params
    indices_block_size = 0
    if has_attn_indices:
        if not isinstance(sparse_params, _IndexedSparseParams):
            raise AttributeError(
                f"{type(sparse_params).__name__} object has no attribute 'indices_block_size'"
            )
        indices_block_size = sparse_params.indices_block_size
    current = forward_args.sparse_runtime_params
    is_skip_softmax = isinstance(sparse_params, SkipSoftmaxParams)
    if (
        not is_skip_softmax
        and current.sparse_kv_indices is kv_indices
        and current.sparse_kv_offsets is kv_offsets
        and current.sparse_attn_indices is attn_indices
        and current.sparse_attn_offsets is attn_offsets
        and current.sparse_attn_indices_block_size == indices_block_size
        and current.block_sparse_inputs is block_sparse_inputs
    ):
        return current
    runtime_params = SparseRuntimeParams(
        sparse_kv_indices=kv_indices,
        sparse_kv_offsets=kv_offsets,
        sparse_attn_indices=attn_indices,
        sparse_attn_offsets=attn_offsets,
        sparse_attn_indices_block_size=indices_block_size,
        sparse_attn_kv_lens=current.sparse_attn_kv_lens,
        aux_kv_cache_pool_ptr=current.aux_kv_cache_pool_ptr,
        max_num_ctas_per_seq_kv=current.max_num_ctas_per_seq_kv,
        threshold_scale_factor_prefill=current.threshold_scale_factor_prefill,
        threshold_scale_factor_decode=current.threshold_scale_factor_decode,
        block_sparse_inputs=block_sparse_inputs,
    )
    if is_skip_softmax:
        runtime_params = sparse_params.scheduler.get_runtime_params(
            runtime_params=runtime_params,
            timestep=forward_args.timestep,
            graph_phase=forward_args.sparse_attn_phase,
        )
    return runtime_params
