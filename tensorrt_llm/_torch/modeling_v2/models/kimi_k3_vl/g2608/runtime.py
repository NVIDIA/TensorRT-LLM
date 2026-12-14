# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step-loop hooks the target declares (its ``runtime_hooks`` property).

The target declares the KV cache manager class it needs, a one-kernel decode prologue, a packed
step-input upload and its executor events as engine hooks. While the target is enabled, this
tree's executor reads ``executor_events`` once at construction (``hooks.executor_events``) and
calls them from its overlap loop, and its model engine reads ``decode_prologue`` once at
construction (``hooks.decode_prologue``) and runs it at the start of each step's input
preprocessing, through :class:`DecoderInputPreparer`. For ``pack_step_inputs`` the engine uses its
own batched input commit, which the target's Helix steps may take (``hooks.helix_input_commit``).
The engine reads no other field: it selects the target's cache manager itself and folds the overlap
scheduler's gathers into its own commit. ``RuntimeHooks`` keeps the fields the target fills so that
its declaration still builds.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class RuntimeHooks:
    """The hook fields the target sets (see the module docstring for the ones read here)."""

    kv_cache_manager_cls: Optional[type] = None
    decode_prologue: Optional[Callable[..., Any]] = None
    pack_step_inputs: bool = False
    pack_spec_rng_uploads: bool = False
    step_input_pack_factory: Optional[Callable[..., Any]] = None
    spec_step_fold: Optional[Any] = None
    executor_events: Optional[Any] = None


DEFAULT_RUNTIME_HOOKS = RuntimeHooks()


class _EngineConfigView:
    """``DecoderInputPreparer._config``: the engine's overlap-scheduler setting."""

    __slots__ = ("_engine",)

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    @property
    def disable_overlap_scheduler(self) -> bool:
        return self._engine._disable_overlap_scheduler


class _EngineBuffersView:
    """``DecoderInputPreparer._buffers``: the engine's previous-step offsets, which the overlap
    scheduler's input preparation writes for the step."""

    __slots__ = ("_engine",)

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    @property
    def previous_pos_id_offsets_cuda(self) -> Any:
        return self._engine.previous_pos_id_offsets_cuda

    @property
    def previous_kv_lens_offsets_cuda(self) -> Any:
        return self._engine.previous_kv_lens_offsets_cuda


class DecoderInputPreparer:
    """The decode input preparer the target's decode prologue reads, as a view of this tree's model
    engine (``PyTorchModelEngine``).

    ``_config.disable_overlap_scheduler``, ``mapping``, ``get_runtime_tokens_per_gen_step`` and
    ``_buffers.previous_pos_id_offsets_cuda`` / ``previous_kv_lens_offsets_cuda`` are the engine's
    members of the same meaning (``_disable_overlap_scheduler``, ``mapping``,
    ``get_runtime_tokens_per_gen_step``, ``previous_pos_id_offsets_cuda``,
    ``previous_kv_lens_offsets_cuda``), read when the prologue runs.
    """

    __slots__ = ("_engine", "_config", "_buffers")

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self._config = _EngineConfigView(engine)
        self._buffers = _EngineBuffersView(engine)

    @property
    def mapping(self) -> Any:
        return self._engine.mapping

    def get_runtime_tokens_per_gen_step(self, runtime_draft_len: int) -> int:
        return self._engine.get_runtime_tokens_per_gen_step(runtime_draft_len)


__all__ = ["DEFAULT_RUNTIME_HOOKS", "DecoderInputPreparer", "RuntimeHooks"]
