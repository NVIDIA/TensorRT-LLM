# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts shared by model runners and the engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionBackend
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.steady_graph import SteadyStage

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.sampler.sampler import SampleStateTensors


@dataclass(frozen=True)
class PreparedInputs:
    """Wrap, rather than replace, the keyword arguments passed to a model.

    ``runtime_draft_len`` is the draft length the prepared step runs with.
    ``static_inputs_staged`` is the number of tokens whose input ids and
    positions the preparation already wrote to the CUDA graph's static inputs
    (0: none). ``pre_replay_staged``: it also did the graph's pre-replay hook
    work for those tokens. A SteadyStage defers both writes until replay.
    """

    kwargs: dict[str, Any]
    runtime_draft_len: int = 0
    static_inputs_staged: int = 0
    pre_replay_staged: bool | SteadyStage = False


@dataclass(frozen=True)
class PackedInputs:
    """Packed encode-only inputs and per-call output options.

    The token lists are referenced, not copied, so callers must not mutate them
    while a forward pass is in flight. ``model_inputs`` carries model-specific
    inputs for the batch, not scheduling or lifecycle controls; supported keys
    depend on the runner.
    """

    input_ids: list[int]
    sequence_lengths: list[int]
    multi_item_part_lens: list[list[int]] | None = None
    model_inputs: dict[str, Any] = field(default_factory=dict)
    gather_context_logits: bool = False
    # None keeps device ownership. Otherwise create host logits in the caller's inference mode.
    host_logits_inference_mode: bool | None = None


@dataclass(frozen=True)
class ScheduledInputs:
    """Inputs for one scheduled forward; batch and tensors are borrowed.

    Keep borrowed data valid until GPU consumption completes. Spec enablement
    is independent of draft length; updates use outputs["runtime_draft_len"].
    Omitting that key preserves the input length without modifying this record.

    ``inputs_staged`` lets a caller overlap forwards. A runner that reuses host
    staging memory across calls records it on the forward's stream once the
    stream has consumed that memory; the caller waits on it before the next
    forward, which may then run while this one is still executing.
    """

    batch: ScheduledRequests
    new_tensors_device: SampleStateTensors | None = None
    cache_indirection_buffer: torch.Tensor | None = None
    gather_context_logits: bool = False
    enable_spec_decode: bool = False
    runtime_draft_len: int = 0
    inputs_staged: torch.cuda.Event | None = None


@dataclass(frozen=True)
class RunnerConfig:
    """Immutable settings shared by encoder and decoder runners."""

    max_batch_size: int
    max_num_tokens: int
    max_seq_len: int
    max_beam_width: int
    without_logits: bool
    attention_backend: type[AttentionBackend]


class ModelRunner(ABC):
    """Shared lifecycle for scheduled and packed model execution."""

    def release_graphs(self, *, release_nccl_window_owners: bool = True) -> None:
        """Release captured graphs before their referenced resources are replaced.

        The caller must stop execution and synchronize outstanding work first.
        This keeps the model and compiled/autotuned state available for another
        warmup with new resources. Runners without graphs need no action.
        """

    def wait_for_input_copy(self) -> None:
        """Wait before host input is reused, if the runner owns async copies."""


class ScheduledModelRunner(ModelRunner):
    """Execute scheduled requests with explicit runtime dependencies."""

    def warmup(self, resource_manager: ResourceManager) -> None:
        """Prepare execution, including optional graph capture, when needed."""

    @abstractmethod
    def forward(
        self,
        inputs: ScheduledInputs,
        *,
        resource_manager: ResourceManager,
        is_dummy: bool = False,
    ) -> dict[str, Any]:
        """Return model outputs with an optional ``runtime_draft_len`` update.

        ``is_dummy`` marks warmup and memory-profiling passes.
        """
