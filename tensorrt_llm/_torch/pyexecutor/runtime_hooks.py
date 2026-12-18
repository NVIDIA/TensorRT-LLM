# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Step-loop behaviour a model may opt into, read through ``runtime_hooks_of``.

A model declares its hooks as ``runtime_hooks`` (an instance attribute, a class
attribute or a property). Every field defaults to off, and a model that declares
nothing gets ``DEFAULT_RUNTIME_HOOKS``: the step loop, the samplers and the
attention metadata then run exactly as they do without this module. Every
engine call site of a hook runs its original statement when the hook is off.

The step-input, sampler, step-loop-stream and overlap-offsets hooks change
*where* and *how* the step loop moves data, never what a forward computes. The context-admission hook changes only
which of the scheduled context requests a step runs under attention data
parallelism; it never holds a generation request. The KV-cache-manager-class
hook changes which class the executor builds the KV cache manager as -- the
resolved class or a subclass of it, which may lay its pool out differently --
never what a forward computes from the cache. The head-split hook moves whole KV heads of a deep context chunk to
other attention-DP ranks inside the forward; the result is the same. The protocols below state
only the methods an engine call site needs; the objects that implement them
are owned by the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Protocol, Sequence

if TYPE_CHECKING:
    import torch


class StepInputStagerSource(Protocol):
    """Opens a step-input staging window on the decode steps it supports."""

    def begin_if_eligible(
        self,
        runner: Any,
        requests: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        new_tensors_device: Any,
        *,
        graph_replay: bool,
        is_dummy: bool,
        enable_spec_decode: bool,
        promoted: bool,
    ) -> Optional["StepInputStager"]:
        """Open the window for this step and return its stager, or None to keep the native
        preparation."""


class StepInputStager(Protocol):
    """One decode step's input preparation, recorded and issued as one launch.

    While its window is open, the stager sets itself as ``step_input_stager`` on
    the runner, the attention metadata and the speculative metadata it was
    opened on, and resets that attribute to None at ``end`` and ``discard``.
    Every call site reads the attribute and runs its original statement when it
    is None.

    ``copy``, ``overlap_inputs`` and ``block_offsets`` return True when the
    stager recorded the write, and False when it declines it; on False the call
    site runs its original statement. A stager that declines a write first
    issues every write it recorded, then declines every later write of the
    window, so the rest of the preparation runs natively and in its original
    order. ``end`` issues every recorded write; ``discard`` drops them after a
    failed preparation.

    The speculative metadata's slot-id table upload
    (``SpecMetadata._upload_batch_slot_ids``) goes to ``copy`` only when the
    stager sets ``stages_batch_slot_ids`` True; without that attribute it is
    issued natively.
    """

    def copy(self, dst: "torch.Tensor", src: "torch.Tensor") -> bool:
        """Record ``dst.copy_(src, non_blocking=True)`` for a host ``src``."""

    def overlap_inputs(
        self,
        runner: Any,
        *,
        new_tokens_device: "torch.Tensor",
        new_tokens_lens_device: "torch.Tensor",
        next_draft_tokens_device: "torch.Tensor",
        previous_batch_indices: Sequence[int],
        previous_pos_indices: Sequence[int],
        num_tokens: int,
        num_draft_tokens: int,
        tokens_per_gen_step: int,
        num_extend_requests: int,
    ) -> bool:
        """Record the overlap scheduler's writes of the previous step's outputs into the inputs."""

    def block_offsets(
        self,
        manager: Any,
        dst: "torch.Tensor",
        request_ids: Sequence[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
    ) -> bool:
        """Record ``manager.copy_batch_block_offsets(dst, ...)``."""

    def end(self, inputs: dict) -> None:
        """Close the window and issue the recorded writes."""

    def discard(self) -> None:
        """Close the window after a failed preparation; the recorded writes are dropped."""

    def static_inputs(self) -> Optional[tuple]:
        """``(input_ids ptr, position_ids ptr, tokens)`` the last ``end`` also wrote into the
        CUDA graph's static inputs, or None when the replay must copy them."""


class SamplerStoreWriter(Protocol):
    """Stores a speculative sampler step's outputs and copies the store to the host in one launch."""

    def store_and_copy_out(
        self,
        sampler: Any,
        slots: Sequence[int],
        new_tokens: "torch.Tensor",
        next_new_tokens: "torch.Tensor",
        new_tokens_lens: "torch.Tensor",
        next_draft_tokens: "torch.Tensor",
        verify_lens: Optional["torch.Tensor"],
    ) -> Optional[tuple]:
        """Scatter the outputs into the store rows ``slots`` and copy the store to the host.

        Returns the host copies of the store's ``new_tokens``, ``new_tokens_lens``
        and ``next_draft_tokens``, or None, having written nothing, when the
        sampler must store and copy them itself.
        """


class OverlapOffsetsApplier(Protocol):
    """Applies the overlap scheduler's two input corrections of a speculative decode step.

    ``_preprocess_inputs`` adds the previous step's accepted-token offsets to the
    generation rows' position ids and KV lengths with two in-place adds. An
    applier may issue both as one launch; on False the call site runs its two
    original statements.
    """

    def apply(
        self,
        position_ids: "torch.Tensor",
        position_offsets: "torch.Tensor",
        kv_lens: "torch.Tensor",
        kv_lens_offsets: "torch.Tensor",
    ) -> bool:
        """Issue ``position_ids += position_offsets`` and ``kv_lens += kv_lens_offsets``
        (equal-length int32 views), or return False, having issued nothing."""


class ContextAdmission(Protocol):
    """Which scheduled context requests a step runs, under attention data parallelism.

    The executor calls ``admit`` once per ``_schedule`` on every attention-DP rank,
    after attention-DP balancing (when enabled) and before batch waiting, with the
    context requests scheduled so far and the scheduler output; the step runs the
    context requests ``admit`` returns. Generation requests stay the scheduler
    output's. Every rank calls ``admit`` at the same point of every schedule, so it
    may run collectives over the TP group.

    ``idle_hold`` is True when the last ``admit`` on ``executor`` held every rank
    with no step to run: the executor then leaves an empty scheduled batch unpadded
    (``_pad_empty_attention_dp_batch``), so no rank runs a forward this iteration.
    """

    def admit(self, executor: Any, context_requests: list, scheduler_output: Any) -> list:
        """The context requests this rank's step runs."""

    def idle_hold(self, executor: Any) -> bool:
        """Whether the last ``admit`` on ``executor`` held every rank idle."""


class ForwardRowsWriter(Protocol):
    """Records, before each forward, how many of the step's rows are real (a model's padding-aware ops read it)."""

    def before_forward(self, scheduled_requests: Any) -> None:
        """Called by the executor right before the model forward of ``scheduled_requests`` (the
        batch before the engine's CUDA-graph padding), on the forward's stream; it may only
        enqueue device writes the forward reads, never change the batch."""


class HeadSplitSink(Protocol):
    """Takes the step's context head-split plan (``head_split_plan.HeadSplitPlan``) under attention DP.

    The executor builds the plan on every attention-DP rank from the rows every rank all-gathered before the forward
    (the batch it forwards, after the KV connector took out chunks that wait on a prefix load), with
    ``head_split_plan.build_plan`` and this sink's ``num_kv_heads`` / ``rx_cap`` / ``fuse_takes`` / ``fuse_ratio`` /
    ``rx_bytes``. It hands the plan, or None for a step that does not split, to ``set_plan`` right before every model
    forward, host only and with no collective. A model that refuses a plan runs the step unsplit; the split itself
    (copies, helper launches, O return) is the model's."""

    num_kv_heads: int
    rx_cap: int
    stg_cap: int
    o_cap: int

    def fuse_takes(self, q_lens: tuple, kv_lens: tuple, pure_context: bool) -> bool:
        """Whether the fused global-layer attention kernel may run this rank's whole context call (per chunk: new
        tokens, prefix + new tokens; pure_context: no generation request or dummy in the forward), i.e. a split owner
        can run it; a call it may not run never splits."""

    def fuse_ratio(self, q_lens: tuple, kv_lens: tuple) -> float:
        """The fused kernel's predicted time on this whole call over the time of what the context route would run on it
        (1.0 where the kernel is measured faster outright); the plan charges a split owner's remaining work at
        max(1, ratio). Optional: a sink without it is taken as 1.0."""

    def rx_bytes(self, new_len: int, prefix_len: int) -> int:
        """A helper's receive-buffer bytes for one 2-head share of this chunk, per layer parity."""

    def share_kv_bytes(self, new_len: int, prefix_len: int) -> int:
        """The owner's local gather-staging bytes for one share of this chunk (cap: stg_cap)."""

    def o_bytes(self, new_len: int) -> int:
        """The owner's O-staging bytes for one share of this chunk, as laid out (cap: o_cap)."""

    def set_plan(self, plan: Optional[Any]) -> None:
        """The plan of the forward that follows (None: today's path)."""


class KvCacheManagerClass(Protocol):
    """The KV cache manager class a model has the executor build.

    ``KvCacheCreator`` resolves the class from the model config and the KV cache config
    (``get_kv_cache_manager_cls``, then its own V2 fallback rules) and hands the result to
    this hook once per manager it builds -- the KV-estimation manager and the serving
    manager alike. The hook returns the class to build: ``resolved`` itself to keep it, or
    a subclass of ``resolved`` (the executor refuses anything else), so every class method
    the creator sizes the pool with is still the resolved class's unless the subclass
    overrides it.
    """

    def __call__(self, resolved: type, kv_cache_config: Any) -> type:
        """The class to build in place of ``resolved``."""


@dataclass(frozen=True)
class RuntimeHooks:
    """The step-loop hooks a model opts into. All off by default."""

    # Decode input preparation recorded and issued as one launch per step: opens the
    # step's StepInputStager window (see StepInputStagerSource).
    step_input_stager: Optional[StepInputStagerSource] = None
    # The speculative sampler's store update and host copy in one launch (see SamplerStoreWriter).
    sampler_store_writer: Optional[SamplerStoreWriter] = None
    # Run the overlap executor loop with the execution stream as its thread's current stream.
    # By default the forward runs on the execution stream and the sampler and the next
    # step's input preparation on the thread's own stream, ordered by two cross-stream
    # waits per step (the sampler waits for the forward, the next forward waits for the
    # sampler); on one stream the same work runs in the same host order with no
    # cross-stream wait between two forwards. Every dependency the waits expressed holds
    # on one stream, so only overlap between the two streams is given up.
    step_loop_on_execution_stream: bool = False
    # The overlap scheduler's position-id and KV-length corrections of a speculative decode
    # step issued by the model's applier (see OverlapOffsetsApplier) instead of two adds.
    overlap_offsets_applier: Optional[OverlapOffsetsApplier] = None
    # Commit a disaggregated-generation request's received prompt blocks for reuse right after the step's forward
    # is launched instead of before it: the commit is host work, and the request itself never reads the reuse
    # tree (DisaggTransferCoordinator.commit_deferred_gen_receives).
    defer_gen_reuse_commit: bool = False
    # Which scheduled context requests each attention-DP step runs (see ContextAdmission).
    context_admission: Optional[ContextAdmission] = None
    # The KV cache manager class the executor builds for this model (see KvCacheManagerClass).
    kv_cache_manager_class: Optional[KvCacheManagerClass] = None
    # Called before every model forward with the unpadded batch (see ForwardRowsWriter).
    forward_rows: Optional[ForwardRowsWriter] = None
    # Takes each attention-DP context step's head-split plan before the forward (see HeadSplitSink).
    head_split: Optional[HeadSplitSink] = None


DEFAULT_RUNTIME_HOOKS = RuntimeHooks()


def runtime_hooks_of(model: object) -> RuntimeHooks:
    """The hooks ``model`` declares, or the all-off default when it declares none.

    Declaring hooks is optional for every model class, so absence is the common
    case and means the default.

    Raises:
        TypeError: if ``model.runtime_hooks`` is neither None nor a ``RuntimeHooks``.
    """
    hooks = getattr(model, "runtime_hooks", None)
    if hooks is None:
        return DEFAULT_RUNTIME_HOOKS
    if not isinstance(hooks, RuntimeHooks):
        raise TypeError(
            f"{type(model).__name__}.runtime_hooks must be a RuntimeHooks, got {type(hooks).__name__}"
        )
    return hooks
