# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-loop behaviour a model may opt into, read once by the engine.

A model declares its hooks as ``runtime_hooks`` (an instance attribute or a class
attribute). Every field defaults to off, and a model that declares nothing gets
``RuntimeHooks()``: the step loop, the samplers and the attention metadata then
run exactly as they do without this module.

The hooks change *where* and *how* the step loop moves data, or how the engine
sizes and manages its resources (device memory, cache pages, scheduling), never
what a forward computes. Each one is armed only by a model that has measured it
on its own deployment; none is a general default.

A modeling-v2 target declares them on the registered (outer) model class, the
class the loader resolves and the engine holds as ``model_engine.model``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Protocol, Sequence, Tuple

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    from .resource_manager import KVCacheCompressionManager
    from .step_inputs import StepInputPack


class SpecStepFold(Protocol):
    """Speculative step-input staging folded into the previous step's forward.

    A one-model speculative step ends by storing its accepted tokens, draft
    tokens and lengths into the sampler's per-slot store, and the next step
    begins by gathering those values back into the engine's flat input buffers.
    A model that implements this protocol does both inside its last draft pass:
    it writes the sampler store and stages the next step's inputs directly, and
    the engine and the sampler skip their copies on the steps where it did.

    The object is owned by the model; the engine and the sampler only call it.
    Every method is host-side bookkeeping or a single kernel launch on the
    current stream.
    """

    def bind_engine_buffers(
        self,
        input_ids: "torch.Tensor",
        draft_tokens: "torch.Tensor",
        position_id_offsets: "torch.Tensor",
        kv_lens_offsets: "torch.Tensor",
        max_batch_size: int,
    ) -> None:
        """Receive the engine's persistent speculative input buffers, once, at construction."""

    def bind_sampler_store(self, store: object) -> None:
        """Receive the speculative sampler's persistent per-slot store, once, at construction."""

    def begin_step(self, seq_slots: Optional[list[int]], num_rows: int) -> bool:
        """Start a step of ``num_rows`` generation rows.

        ``seq_slots`` are those rows' sequence slots on a decode-only step whose
        rows all have one, else None: the forward then stores nothing for them.
        Returns whether the previous step's forward staged its inputs for
        ``seq_slots``; the engine additionally checks that this step adds no
        inputs of its own before it skips its gathers.
        """

    def gather(
        self,
        new_tokens: "torch.Tensor",
        next_draft_tokens: "torch.Tensor",
        new_tokens_lens: "torch.Tensor",
        previous_slots: "torch.Tensor",
        previous_pos_indices: "torch.Tensor",
        previous_batch_len: int,
        tokens_per_gen_step: int,
        draft_token_buffer_width: int,
        num_tokens: int,
        num_draft_tokens: int,
        first_previous_row: int,
    ) -> bool:
        """Do the engine's previous-batch gathers in one launch.

        Writes the engine buffers exactly as the engine's own gathers would,
        including zeroing both offset buffers outside the gathered range.
        Returns False, having written nothing, when it cannot take the step.
        """

    def sampler_rows_stored(self, outputs: dict, num_skip: int, seq_slots: list[int]) -> bool:
        """Whether the forward already stored this step's outputs for ``seq_slots`` into the sampler store."""

    def scatter(
        self,
        seq_slots: "torch.Tensor",
        new_tokens: "torch.Tensor",
        next_new_tokens: "torch.Tensor",
        new_tokens_lens: "torch.Tensor",
        next_draft_tokens: "torch.Tensor",
    ) -> bool:
        """Store the step's outputs into the sampler store in one launch.

        Returns False, having written nothing, when it cannot take the step.
        """


class MsaKvUpdate(Protocol):
    """Advance the MSA decode kernels' per-request state after the KV lengths moved.

    Called by ``MiniMaxM3MsaSparseAttentionMetadata.on_update_kv_lens`` with the
    metadata's own buffers; recomputes the attended lengths, the new tokens'
    cache slots and their valid-block counts in one launch, exactly as the
    metadata's own update does. Returns False, having written nothing, when it
    cannot take the step.
    """

    def __call__(
        self,
        kv_lens: "torch.Tensor",
        kv_lens_staged: "torch.Tensor",
        seq_lens: "torch.Tensor",
        q_batch_row: "torch.Tensor",
        q_intra: "torch.Tensor",
        block_table: "torch.Tensor",
        tokens_per_block: int,
        batch: int,
        total_q: int,
        msa_seq_lens: "torch.Tensor",
        cu_kv_lens: Optional["torch.Tensor"],
        out_cache_loc: "torch.Tensor",
        n_valid_blocks: Optional["torch.Tensor"],
    ) -> bool: ...


class MsaKvUpdateTail(Protocol):
    """``MsaKvUpdate`` that also writes -1 over ``out_cache_loc[tail_start:]`` (the slots past the live ones, which
    the metadata otherwise invalidates with a fill of its own inside the forward) in the same launch.

    The metadata calls it only with ``total_q <= tail_start < len(out_cache_loc)``. Returns False, having written
    nothing, when it cannot take the step; the metadata then fills the tail and runs the plain update.
    """

    def __call__(
        self,
        kv_lens: "torch.Tensor",
        kv_lens_staged: "torch.Tensor",
        seq_lens: "torch.Tensor",
        q_batch_row: "torch.Tensor",
        q_intra: "torch.Tensor",
        block_table: "torch.Tensor",
        tokens_per_block: int,
        batch: int,
        total_q: int,
        msa_seq_lens: "torch.Tensor",
        cu_kv_lens: Optional["torch.Tensor"],
        out_cache_loc: "torch.Tensor",
        n_valid_blocks: Optional["torch.Tensor"],
        tail_start: int,
    ) -> bool: ...


@dataclass(frozen=True)
class MsaRuntimePolicy:
    """MiniMax-M3 MSA metadata preparation a model may opt into.

    Every option changes how a step's selection and cache-write tables reach
    the device, not which blocks are attended.
    """

    # A step whose every query token has at most top-k valid blocks attends all
    # of them, so its selection is the identity table: prepare stages that table
    # instead of a scoring plan, and decode CUDA graphs are keyed by short and
    # long contexts.
    short_sequence_identity: bool = False
    # The model's one-launch replacement for the update after the KV lengths move.
    kv_update: Optional[MsaKvUpdate] = None
    # Skip a block-table copy whose inputs equal the previous step's.
    skip_unchanged_block_offsets: bool = False
    # Build each KV pool view once per pool geometry instead of on every attention call.
    reuse_pool_views: bool = False
    # kv_update that also invalidates the out-cache-loc tail in its launch, instead of the metadata's own fill
    # before it (one launch fewer per step).
    # MV2-EXCEPTION(modelcore): engine attention metadata - msa.kv_update_tail: the MSA step metadata's KV-length update
    # calls the model's one-launch update that also fills the out-cache-loc tail; the engine builds that metadata and
    # hands it the policy before the model runs.
    kv_update_tail: Optional[MsaKvUpdateTail] = None


@dataclass(frozen=True)
class SparseAttentionClasses:
    """A model's own warmup steps for its sparse attention algorithm, used in place of the engine's. Its attention
    backend and KV cache manager classes are ``RuntimeHooks.attention_backend_cls`` / ``kv_cache_manager_cls``."""

    # Wraps the decoder warmup (``DecoderRunner.warmup``); called with the runner, returns a context manager.
    warmup_scope: Optional[Callable[[Any], Any]] = None
    # Replaces the sparse indexer prewarm the decoder warmup runs (called with the runner and its KV cache manager).
    indexer_prewarm: Optional[Callable[[Any, Any], None]] = None


@dataclass(frozen=True)
class CtxDecoderHoldPolicy:
    """Decoder-tail batching on an attention-DP disaggregated context server (``scheduler/ctx_decoder_batch.py``):
    how much of the final windows a pass may hold to the next. The defaults are the engine's own."""

    # The largest rank's final-window rows one pass may hold; the next pass runs them with its own.
    max_rows: int = 1536
    # Passes one request's final window may be held in total.
    max_times: int = 1
    # Also hold under forced context chunking (branch snapshots), cutting a chunk only where every
    # expected snapshot point still ends a chunk.
    forced_chunking: bool = False

    def __post_init__(self) -> None:
        if self.max_rows < 1 or self.max_times < 1:
            raise ValueError(
                f"CtxDecoderHoldPolicy needs max_rows >= 1 and max_times >= 1, got "
                f"{self.max_rows} and {self.max_times}"
            )


@dataclass(frozen=True)
class QsaRuntimePolicy:
    """QSA sparse-attention metadata preparation a model may opt into.

    Every option changes how a decode step's page and row tables reach the device, not their values.
    """

    # A steady one-model MTP decode step (steady_spec_prepare.py) advances the QSA metadata with
    # QSAAttentionMetadata.prepare_steady_decode_step instead of its full prepare(): the KV lengths from the
    # staging kernel, and the block offsets copied and unscaled only for a KV cache manager whose
    # batch_block_table_key changed.
    steady_decode: bool = False
    # With steady_decode, on a CUDA-graph decode step under the overlap scheduler: the step does not launch
    # the QSA row mapping, which the forward rewrites before any reader (the KV-length correction's
    # on_update_kv_lens, or a decode prologue that writes the mapping), and a changed block table is copied
    # and unscaled in one launch (triton_qsa_copy_block_offsets) where the manager's copy is the plain one.
    steady_replay_gap: bool = False


@dataclass(frozen=True)
class DFlashRuntimePolicy:
    """DFlash capabilities that the target declares.

    Before model construction, the loader reads only class attributes.
    Targets with an instance property use the default policy at that stage.
    """

    # Whether the standalone MLA drafter stores context in KV pages for this mapping and disaggregation mode.
    uses_paged_context: Optional[Callable[[Mapping, bool], bool]] = None
    # The target worker can do rejection sampling over the flattened Helix TP group.
    supports_helix_rejection_sampling: bool = False
    # The target stores the standalone DSpark context in worker buffers or draft layers.
    # The engine skips the separate draft KV cache manager.
    standalone_dspark_owns_context: bool = False
    # A standalone DSpark context drafter projects captures and transfers its draft pages.
    supports_context_kv_only: bool = False


class ContextChunkCostPass(Protocol):
    """Per-iteration context chunk cost tracker used by ``KVCacheV2Scheduler``.

    Call contract enforced by ``KVCacheV2Scheduler``:

    - ``hold`` and ``release`` mirror ``BudgetTracker.hold`` and ``BudgetTracker.release`` for
      token holds in the pass (starvation shares and any per-pass token cap hold).
    - ``has_budget(chunk_unit_size)`` returning ``False`` stops further context scheduling for the
      pass, except when the scheduler's liveness floor applies (the first charged context chunk of
      a pass, or a starved request holding a reserved share).
    - ``max_chunk_tokens(position, reserved_tokens=...)`` returns the cost-capped chunk length at
      cached start ``position``; a result ``<= 0`` skips the request unless a scheduler liveness
      floor applies. ``reserved_tokens`` is the token budget still reserved for later requests in
      the pass (for example, remaining Pass-2 starved shares).
    - ``commit(position, chunk_tokens)`` runs only after a context-only chunk is scheduled with a
      positive token charge (never on DEFER, SKIP, STOP, or 0-token asynchronous connector parks).
    """

    def hold(self, num_tokens: int) -> None:
        """Reserve cost corresponding to *num_tokens* held in the pass."""

    def release(self, num_tokens: int) -> None:
        """Release cost previously reserved by ``hold``."""

    def has_budget(self, chunk_unit_size: int) -> bool:
        """Whether enough cost budget remains to attempt another context chunk."""

    def max_chunk_tokens(self, position: int, *, reserved_tokens: int = 0) -> int:
        """Return the maximum chunk size in tokens at cached start *position*."""

    def commit(self, position: int, chunk_tokens: int) -> None:
        """Record a committed chunk of *chunk_tokens* tokens starting at *position*."""


class ContextChunkCostPolicy(Protocol):
    """Factory for per-iteration context chunk cost trackers on ``RuntimeHooks``."""

    def begin_pass(self, max_num_tokens: Optional[int]) -> Optional[ContextChunkCostPass]:
        """Create a pass-scoped cost tracker for one scheduling iteration, or None to disable."""


class _QuadraticKvCostPass:
    """Per-iteration tracker capping summed effective-token cost plus holds in a pass.

    Each committed chunk of length ``U`` at cached start ``C`` adds
    ``U * (1 + (C + 0.5 * U) / kv_ref_tokens)`` effective tokens against ``max_effective_tokens``.
    """

    __slots__ = (
        "max_num_tokens",
        "max_effective_tokens",
        "kv_ref_tokens",
        "min_first_chunk_tokens",
        "effective_tokens_used",
        "effective_tokens_held",
        "ctx_requests_committed",
    )

    def __init__(
        self,
        *,
        max_num_tokens: int,
        max_effective_tokens: float,
        kv_ref_tokens: float,
        min_first_chunk_tokens: int,
    ) -> None:
        self.max_num_tokens = max_num_tokens
        self.max_effective_tokens = max_effective_tokens
        self.kv_ref_tokens = kv_ref_tokens
        self.min_first_chunk_tokens = min_first_chunk_tokens
        self.effective_tokens_used = 0.0
        self.effective_tokens_held = 0.0
        self.ctx_requests_committed = 0

    @property
    def remaining_effective_tokens(self) -> float:
        return self.max_effective_tokens - self.effective_tokens_used - self.effective_tokens_held

    def _proportional_cost(self, num_tokens: int) -> float:
        return self.max_effective_tokens * (num_tokens / self.max_num_tokens)

    def hold(self, num_tokens: int) -> None:
        self.effective_tokens_held += self._proportional_cost(num_tokens)

    def release(self, num_tokens: int) -> None:
        self.effective_tokens_held = max(
            0.0, self.effective_tokens_held - self._proportional_cost(num_tokens)
        )

    def has_budget(self, chunk_unit_size: int) -> bool:
        return (
            self.ctx_requests_committed == 0 or self.remaining_effective_tokens >= chunk_unit_size
        )

    def max_chunk_tokens(self, position: int, *, reserved_tokens: int = 0) -> int:
        min_floor = self.min_first_chunk_tokens if self.ctx_requests_committed == 0 else 0
        rem = self.remaining_effective_tokens
        if reserved_tokens > 0:
            rem -= self._proportional_cost(reserved_tokens)
        if rem <= 0.0:
            return min_floor
        c_ref = self.kv_ref_tokens
        lin = 1.0 + position / c_ref
        return max(min_floor, int(2.0 * rem / (lin + math.sqrt(lin * lin + 2.0 * rem / c_ref))))

    def commit(self, position: int, chunk_tokens: int) -> None:
        self.ctx_requests_committed += 1
        if chunk_tokens > 0:
            self.effective_tokens_used += chunk_tokens * (
                1.0 + (position + 0.5 * chunk_tokens) / self.kv_ref_tokens
            )


@dataclass(frozen=True, kw_only=True)
class QuadraticKvCostBudget:
    """Quadratic KV-weighted context chunk cost policy for disaggregated attention-DP workers.

    Derives the per-pass effective-token budget from the server's ``U_max = max_num_tokens`` as
    ``max_effective_tokens = U_max * (1 + (c_clamp_tokens + 0.5 * U_max) / kv_ref_tokens)`` and
    caps the pass's summed effective-token cost plus proportional holds:
    ``sum(U * (1 + (C + 0.5 * U) / kv_ref_tokens)) + effective_tokens_held <= max_effective_tokens``.
    A single request alone in a pass stays unclamped at ``U_max`` for ``C <= c_clamp_tokens``.

    The scheduler guarantees at least one ``chunk_unit_size`` liveness floor for the first charged
    context chunk of a pass and for any starved Pass-2 request holding a positive share (reserved
    at proportional cost); ``min_first_chunk_tokens`` supplies a larger policy floor for the first
    context chunk. A pass may exceed ``max_effective_tokens`` by those floors or by bidirectional
    multimodal chunk snap-up. Positions reflect ``prepare_context``-settled prefixes (local reuse
    and prefix-reservation connectors); non-reservation synchronous KV-connector loads that shift
    the chunk window later in ``prepare_resources`` are not re-priced.

    Parameter calibration:

    - ``kv_ref_tokens`` (``k1 / k2``): Fit prefill step time as
      ``T(U, C) ~= k1 * U + k2 * U * (C + 0.5 * U)``. Set ``kv_ref_tokens`` to the average KV
      length where quadratic attention time equals linear FFN, MoE, and projection time.
    - ``c_clamp_tokens``: Choose the cached prefix length ``C_clamp`` where a lone chunk begins
      to shrink below ``max_num_tokens``. Derived per server so cold prompts stay unclamped
      across ``max_num_tokens`` configurations.
    - ``min_first_chunk_tokens``: Optional larger floor (default 1024, a multiple of
      ``chunk_unit_size``) for the first context chunk in a pass at large ``C``.
    """

    c_clamp_tokens: float
    kv_ref_tokens: float
    min_first_chunk_tokens: int = 1024

    def __post_init__(self) -> None:
        if not math.isfinite(self.c_clamp_tokens) or self.c_clamp_tokens < 0:
            raise ValueError(
                f"c_clamp_tokens must be finite and non-negative, got {self.c_clamp_tokens}"
            )
        if not math.isfinite(self.kv_ref_tokens) or self.kv_ref_tokens <= 0:
            raise ValueError(f"kv_ref_tokens must be finite and positive, got {self.kv_ref_tokens}")
        if self.min_first_chunk_tokens < 0:
            raise ValueError(
                f"min_first_chunk_tokens must be non-negative, got {self.min_first_chunk_tokens}"
            )

    def begin_pass(self, max_num_tokens: Optional[int]) -> Optional[_QuadraticKvCostPass]:
        if max_num_tokens is None or max_num_tokens <= 0:
            return None
        max_effective_tokens = max_num_tokens * (
            1.0 + (self.c_clamp_tokens + 0.5 * max_num_tokens) / self.kv_ref_tokens
        )
        return _QuadraticKvCostPass(
            max_num_tokens=max_num_tokens,
            max_effective_tokens=max_effective_tokens,
            kv_ref_tokens=float(self.kv_ref_tokens),
            min_first_chunk_tokens=int(self.min_first_chunk_tokens),
        )


class KvBalancedAdmissionPlanner(Protocol):
    """Chooses the requests attention-DP KV-balanced admission admits, and their ranks.

    Used by ``DefaultADPRouter`` in place of its own window and planner when
    ``attention_dp_config.enable_kv_balanced_admission`` is on. Every rank calls it
    with the same all-gathered inputs, so it must be deterministic.
    """

    def window(self, max_new_requests: int, free_slots: int) -> int:
        """Number of requests at the head of the queue to choose among."""

    def plan(
        self,
        *,
        candidate_tokens: list[int],
        candidate_forced: list[bool],
        rank_tokens: list[int],
        rank_num_requests: list[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: list[int],
    ) -> list[tuple[int, int]]:
        """``(candidate_index, rank)`` pairs in admission order.

        The arguments are those of ``adp_router.plan_kv_balanced_admission``.
        """


class DecodePrologue(Protocol):
    """Replaces the decode step's input prologue with one launch.

    Called first in the step's input preprocessing, inside CUDA graph capture
    as well. It decides on the host before any device work; returning False
    keeps the native prologue, and returning True means every engine-visible
    tensor the native prologue writes holds the value it would have written.
    """

    def __call__(
        self, preparer: Any, inputs: Any, *, enable_spec_decode: bool, runtime_draft_len: int
    ) -> bool:
        """``preparer`` is the ``DecoderInputPreparer`` running the step's preprocessing."""


class ExecutorEvents(Protocol):
    """Points in the executor's life a model may act at.

    An implementation may also provide ``on_iteration(iteration)``. The overlap executor loop
    calls it before scheduling each iteration. The hook is for host bookkeeping and must not raise.
    """

    def after_warmup(self) -> None:
        """After warmup and CUDA graph capture, before the first request is served."""

    def before_overlap_loop(self) -> None:
        """Right before the overlap executor loop starts, on every rank; must not raise."""

    def at_shutdown(self) -> None:
        """When the executor loop has completed, during cleanup; must not raise."""


@dataclass(frozen=True)
class OverlapPrefetch:
    """GPU-only TEP configuration that enables prefetch in existing overlap slots by default."""

    attention_tp: int
    moe_ep: int
    batch_size: int

    def matches(self, mapping: Mapping, batch_size: int, has_lower_tier: bool) -> bool:
        return (
            not mapping.enable_attention_dp
            and mapping.attn_tp_size == self.attention_tp
            and mapping.moe_ep_size == self.moe_ep
            and batch_size == self.batch_size
            and not has_lower_tier
        )


@dataclass(frozen=True)
class RuntimeHooks:
    """The step-loop hooks a model opts into. All off by default."""

    # Pack eligible host-to-device copies on decode graph replays. The stock pack
    # issues before or inside replay. A model pack can issue after input preparation.
    pack_step_inputs: bool = False
    # Issue the step-input pack's host copies with one parallel scatter (a program per copy) instead of the
    # serial one-CTA scatter, when their destinations do not overlap (pack_step_inputs).
    pack_parallel_scatter: bool = False
    # Issue the step-input pack inside the replayed graph (a prologue copies a pinned window and scatters it), so no
    # operation is left between the decode graphs (needs pack_parallel_scatter).
    pack_in_graph: bool = False
    # With pack_in_graph: a side copy stream uploads the pinned window into the prologue's own device buffer while the
    # previous graph still runs, so the prologue only waits on that copy and scatters device to device (no host copy
    # at the head of the replay).
    pack_early_copy: bool = False
    # With pack_in_graph: the pack keeps a step epoch, one int64 device counter the graph's prologue increments once per
    # replay and never resets, so in-graph per-step flags can be tagged with it instead of cleared between steps.
    pack_step_epoch: bool = False
    # With pack_early_copy: the model's one-launch prologue, called inside the capture as
    # ``op(window, epoch_or_None, max_desc)``. It writes the window's host copies, then its device copies, zeroes the
    # window's header and increments the epoch, which the default prologue does with two scatter launches and a fill.
    pack_prologue_op: Optional[Callable[[torch.Tensor, Optional[torch.Tensor], int], None]] = None
    # With pack_step_inputs, factory(device) supplies a StepInputPack once per engine.
    # The factory owns its pack options. A subclass that skips the stock initializer
    # must implement begin, stage, flush(in_graph=...) and discard. The runner also
    # reads open, parallel_scatter, in_graph, early_copy, epoch
    # and prologue_op, and can call capture_prologue, quiesce_graph_window and on_graph_replay.
    step_input_pack_factory: Optional[Callable[[torch.device], StepInputPack]] = field(
        default=None, kw_only=True
    )
    # Off by default. When enabled, pinned host buffers prefer the GPU's NUMA node.
    # This covers stock copy packs, steady MTP staging and standard V2 KV block tables
    # for the target and separate draft. Custom packs and cross-attention tables keep
    # their own allocators. DeepSeek V4, CSA2 and the FP4 MLA layout allocate their
    # own block tables.
    # Placement requires managed worker affinity and a compatible launcher memory policy.
    # Small buffers share up to 32 MiB of retained VMM mappings per device and NUMA node.
    # Larger buffers and VMM misses use registered host pages. If placement fails,
    # the executor falls back to the usual PyTorch allocator.
    numa_local_pinned_buffers: bool = field(default=False, kw_only=True)
    decode_prologue: Optional[DecodePrologue] = None
    executor_events: Optional[ExecutorEvents] = None
    # Skip host-to-device metadata copies whose values the destination already holds.
    skip_unchanged_h2d: bool = False
    # With skip_unchanged_h2d: a changed packed 2-D upload stages only each row's changed column span (a page table that
    # gained a page re-sends a few bytes, not every padded row), so the pack keeps fitting the in-graph window.
    h2d_changed_span: bool = False
    # A speculative step under the overlap scheduler re-derives its KV-length metadata (on_update_kv_lens) once,
    # after the forward's KV-length correction, instead of also before it: the first pass's device writes are all
    # rewritten by the second.
    kv_lens_update_once: bool = False
    # The overlap scheduler's speculative step correction (position_ids += position offsets, kv_lens += KV-length
    # offsets) as the model's one launch, called as ``op(positions, position_offsets, kv_lens, kv_lens_offsets)`` on the
    # generation rows; it returns False to decline (the two in-tree adds run).
    spec_offsets_op: Optional[
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], bool]
    ] = None
    # Run the overlap executor loop with the execution stream current, so the
    # loop's own stream work and the forward are ordered on one stream.
    loop_on_execution_stream: bool = False
    # Under multi-rank MPI attention DP, rank 0 sends each admitted request's prompt only to the rank
    # that owns it instead of broadcasting every prompt to every rank (RequestBroadcaster).
    prompts_to_owners: bool = False
    # With TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS=1, Helix generation can replace prompt IDs with zeros.
    # The forward pass, prepare_disagg_generation_request and any embedded drafter must ignore those IDs.
    # A separate draft model must make the same guarantee.
    supports_disagg_gen_skip_prompt_tokens: bool = field(default=False, kw_only=True)
    # After autotuning, keep the fastest profiled tactic per shape on every
    # tensor-parallel rank, so the ranks capture the same kernels.
    merge_tuned_tactics_across_ranks: bool = False
    # On a disaggregated generation server, the autotuner warmup tunes a max_batch_size generation batch after the
    # context batch, as helix ranks do, instead of one generation request: generation-only ops whose shapes grow with
    # the decode batch then run tuned tactics at full batch. Other servers keep their warmup. Read once, when the
    # engine builds its decoder runner config.
    # MV2-EXCEPTION(modelcore): engine executor warmup - autotune_full_generation_batch: the batches the autotuner
    # warmup tunes on; the warmup is the engine's.
    autotune_full_generation_batch: bool = False
    # Scheduling passes between two agreements of the ranks on KV-cache admission failures (at least 64); a failed
    # admission is released at the next agreement, so a longer interval trades that delay for fewer collectives.
    scheduler_failure_vote_every: int = 64
    # Pipeline the executor's per-pass request-count probe so its MPI latency overlaps the pass; a request is admitted
    # at most one pass later. Decided once at load on every rank (MPI, no PP, no synchronized clock, no attention DP).
    pipelined_request_probe: bool = False
    # Stage one-model MTP batches with padding, admissions and same-bucket request changes.
    steady_decode_prepare: bool = False
    # None skips the multi-step protocol. Participating models report their
    # local opt-in so TP ranks can agree before graph capture and scheduling.
    multistep_decode_graph: Optional[bool] = None
    # Streaming: also emit a response on decoding iterations 2..N, so the first
    # counted text reaches the client one step after the first token instead of
    # one stream interval later (a reasoning parser holds a leading reasoning
    # tag back, so the iteration-1 chunk can carry no content). Emission only;
    # tokens are unchanged. 1 keeps the stock schedule.
    first_content_emit_iters: int = 1
    # With TRTLLM_WORKER_DISABLE_GC=1 the worker's postprocess processes freeze their heap and collect from a thread.
    # MV2-EXCEPTION(modelcore): engine response path - postproc_frozen_heap_gc: the worker tells its postproc processes.
    postproc_frozen_heap_gc: bool = False
    # On SM107, run FlashInfer's CuTe DSL MXFP8 GEMM above 32 rows at the pinned tuned tactics of
    # custom_ops/mxfp8_cute_pinned_tactics (bitwise the default tactic's output, faster). The GEMM runner does not
    # know the model, so the executor arms the table process-wide when the model opts in.
    mxfp8_pinned_tactics: bool = False
    # After warmup, log every CuTe DSL / Triton compile as a late compile (tensorrt_llm/_torch/late_compile.py).
    late_compile_detect: bool = False
    # Skip the per-step Philox seed and offset uploads on all-greedy
    # one-model speculative batches (the argmax path never reads them).
    skip_greedy_rng_upload: bool = False
    # Stage the one-model speculative sampler's per-step Philox seed and offset
    # uploads into the step-input pack (pack_step_inputs), or into the steady MTP
    # stager's slab on the steps it prepares, instead of four separate copies.
    pack_spec_rng_uploads: bool = False
    # With steady_decode_prepare: the steady MTP stager writes the one-model speculative sampler's per-step Philox
    # seeds and offsets from a second pinned ring in its staging kernel on the steps it prepares, instead of four
    # host-to-device copies (pack_spec_rng_uploads turns the same ring on together with the step-input pack).
    steady_stage_rng: bool = False
    # The one-model speculative step's small per-step uploads: the accepted-draft
    # counts join the step-input pack, and the spec sampler keeps its slot ids in
    # a device buffer it re-uploads only when they change.
    spec_small_h2d: bool = False
    # Stage a decode step's inputs in fewer launches: attention metadata through a
    # private copy stream; a graph replay's ids, positions and speculative inputs in one launch each.
    stage_decode_inputs: bool = False
    # Capture the decode CUDA graphs (at most 256 tokens per step) on a high-priority stream.
    prioritize_decode_graphs: bool = False
    # Under attention DP, the graph-shape exchange also agrees on replaying one captured
    # generation-only graph, whose shape fixes every rank's input counts; a speculative step
    # then skips the all-gather of those counts.
    skip_adp_count_gather: bool = False
    # A generation-only one-model speculative step verifies its hidden states as they are: the
    # decoder inputs gather every row there, in order.
    skip_verify_row_gather: bool = False
    # Speculative step-input staging folded into the forward (see SpecStepFold).
    spec_step_fold: Optional[SpecStepFold] = None
    # Copy the one-model speculative sampler's per-slot store to the host on the sampler's D2H side
    # stream, so those copies overlap the next step's input staging instead of preceding it.
    sampler_d2h_side_stream: bool = False
    # The one-model speculative sampler keeps a forward's int32 non-finite request flags
    # (NONFINITE_REQUEST_FLAGS_KEY) in its per-slot store: the side-stream store update moves them,
    # and the host reads them from the store's one copy. The flags stay valid until that update ran,
    # as the other outputs it moves do.
    sampler_store_nonfinite_flags: bool = False
    # Time the iteration log's device step with one timing event per iteration boundary, recorded on a side
    # stream that waits for the current stream, instead of an end and a start event back to back on the
    # current stream (the same instant, with no GPU work between them). The reported step times are unchanged.
    iteration_timing_one_event: bool = False
    # Record the per-request perf-metrics timing events (return_perf_metrics) on a side stream that waits for
    # the current stream, so a timing record does not cost the current stream. The elapsed times are unchanged.
    perf_metrics_timing_side_stream: bool = False
    # Upload the warmup expert placement's per-forward live-row bounds and row masks in one side-stream copy that
    # starts with the forward's own work, instead of launches right before it; the counted rows are unchanged.
    # MV2-EXCEPTION(modelcore): engine executor loop - warmup_placement_side_upload: the engine's decoder runner
    # uploads the placement controller's inputs; model code is not on that path.
    warmup_placement_side_upload: bool = False
    # Seconds between the iteration statistics' device-memory reads; None keeps the engine's period.
    # MV2-EXCEPTION(modelcore): engine statistics - iteration_stats_mem_refresh_s: the statistics are the executor's.
    iteration_stats_mem_refresh_s: Optional[float] = None
    # The one-model speculative sampler's tail bookkeeping without its no-op launches, bitwise the same outputs
    # (copied to spec_metadata.tail_bookkeep).
    # MV2-EXCEPTION(modelcore): engine executor loop - spec_tail_bookkeep: the engine copies it to
    # SpecMetadata.tail_bookkeep, which the shared one-model speculative sampler reads to drop its no-op tail launches;
    # those sampler methods have no protected seam a model-owned worker could override.
    spec_tail_bookkeep: bool = False
    # With context_onehot_index_fill: write each padding slot's one-hot draft-probability rows with two fills of a
    # basic-indexed view, which take the slot and the value as kernel arguments, instead of a pinned upload of the
    # slot list for two index_fill_ launches (SpecMetadata.padding_onehot_fills, set by the decoder runner on this
    # model's spec metadata only).
    # MV2-EXCEPTION(modelcore): engine executor loop - padding_onehot_fills: the engine's input preparation writes the
    # padding one-hot draft-prob rows; model code is not on that path.
    padding_onehot_fills: bool = False
    # Write the context one-hot draft-probability rows with index_fill_ instead of an advanced-index put that
    # synchronizes the host with the GPU (SpecMetadata.context_onehot_index_fill, set by the decoder runner on this
    # model's spec metadata only).
    # MV2-EXCEPTION(modelcore): engine executor loop - context_onehot_index_fill: the engine's input preparation writes
    # the context one-hot draft-prob rows with index_fill_ (no host sync); model code is not on that path.
    context_onehot_index_fill: bool = False
    # The steady decode prepare also admits a first decode step whose drafts still need one-hot draft-probability
    # rows (drafts received from a context server), and writes those rows as a full input pass does.
    # MV2-EXCEPTION(modelcore): engine executor loop - steady_onehot_admission: the engine's input preparation admits
    # the step; model code is not on that path.
    steady_onehot_admission: bool = False
    # The model's DSpark worker draws sampled Markov-head drafts through the installed ancestral block or glue
    # override even when ``use_ancestral_draft_sampling`` is unset (DSparkWorker.enable_ancestral_override, called by
    # the decoder runner on this model's spec worker only). An explicit False keeps it off.
    # MV2-EXCEPTION(modelcore): engine executor loop - dspark_ancestral_override: the engine turns ancestral draft
    # sampling on for the DSpark worker that the shared one-model speculative model builds, which gives the target no
    # worker subclass; it changes the acceptance length, so its load-time switch
    # TRTLLM_DSPARK_DISABLE_ANCESTRAL_OVERRIDE stays.
    dspark_ancestral_override: bool = False
    # A context step drafts the first block of the requests whose prefill it completes (DSv4DSparkWorker).
    # MV2-EXCEPTION(modelcore): engine executor loop - dspark_context_draft: the engine's input preparation lists them.
    dspark_context_draft: bool = False
    # MiniMax-M3 MSA metadata preparation.
    msa: MsaRuntimePolicy = MsaRuntimePolicy()
    # QSA sparse-attention metadata preparation.
    qsa: QsaRuntimePolicy = QsaRuntimePolicy()
    # Device memory, in bytes, the executor leaves outside the PyTorch cap for driver allocations made after
    # setup (streams, events, copy launches of the KV cache manager and transfer agents, CUDA IPC mappings of
    # peer buffers, kernel attribute and module loads), up to the memory free at that point. None keeps the
    # engine's default margin (1 GiB). The KV cache budget does not change.
    torch_mem_safety_margin: Optional[int] = None
    # With long-prefill demotion enabled by config or environment, the
    # KV cache manager V2 scheduler classifies context requests by the prefix cache rather than
    # the router's estimate alone: an estimate above the threshold is checked once against the
    # radix tree (read-only probe), a request that already holds its cache is judged by its exact
    # remainder, and a request ordered as short whose first preparation shows a long remainder is
    # retried after the rest of the iteration. Without demotion it does nothing.
    exact_context_demotion: bool = False
    # Optional per-iteration context chunk cost policy (e.g., ``QuadraticKvCostBudget``).
    # Active only on disaggregated attention-DP workers for context-only requests when chunked
    # prefill is enabled and the chunking policy is not FORCE_CHUNK; prices prefixes settled in
    # ``prepare_context`` (not post-sizing synchronous connector shifts). None disables it.
    context_chunk_cost_policy: Optional[ContextChunkCostPolicy] = None
    # Plain requests (beam width 1, no guided decoding) take short paths through the executor's, the KV cache
    # manager V2 scheduler's and the one-model speculative sampler's per-request loops, with the same results.
    lean_request_loops: bool = False
    # Replaces the attention-DP KV-balanced admission's window and planner
    # (attention_dp_config.enable_kv_balanced_admission); None keeps the engine's.
    kv_balanced_admission_planner: Optional[KvBalancedAdmissionPlanner] = None
    # Prefer a cached prefix over the soft request quota when routing prefill work.
    prefer_cached_prefix: bool = field(default=False, kw_only=True)
    # Let runnable requests use the slots and tokens of requests waiting for an active prefix.
    lend_prefix_wait_budget: bool = field(default=False, kw_only=True)
    # Keep the last two committed sliding windows on each continuing prefix.
    retain_prefix_windows: bool = field(default=False, kw_only=True)
    # The prefill kernels accept KV-block boundaries within a scheduler chunk unit.
    # MV2-EXCEPTION(modelcore): the V2 scheduler assigns the chunk before the model sees its rows.
    block_aligned_context_chunks: bool = field(default=False, kw_only=True)
    # A subclass of the KV cache manager class the engine resolves for the model's own KV cache; the
    # engine builds this subclass instead (KvCacheCreator rejects a class that is not a subclass). A
    # separate draft model's KV cache manager is resolved from the draft model and does not use it.
    # A `MambaHybridCacheManagerV2` subclass for a model whose class declares no recurrent state is
    # built by the attention-only or MLA branch of `_create_kv_cache_manager`; the recurrent-state
    # developer guide says what it then handles itself. None keeps the resolved class.
    kv_cache_manager_cls: Optional[type] = None
    # The model's own cold-page codec for its KV cache when no kv_cache_compression_config is set:
    # called once, with the KV cache config, before the KV cache manager is built; returns a
    # KVCacheCompressionManager that provides a cold-page codec (`provides_cold_page_codec`), or
    # None. None keeps the default (no codec: pages leave the GPU as they are).
    cold_page_codec: Optional[Callable[[KvCacheConfig], Optional[KVCacheCompressionManager]]] = None
    # The model's own sparse attention warmup steps (None: the engine's).
    # MV2-EXCEPTION(modelcore): engine executor warmup - sparse_attention (warmup_scope, indexer_prewarm): the model's
    # MSA indexer prewarm and phase scope run inside DecoderRunner.warmup, which the engine owns; the backend / KV-
    # manager classes use the attention_backend_cls / kv_cache_manager_cls fields.
    sparse_attention: Optional[SparseAttentionClasses] = None
    # Standalone-drafter KV pool: ceil(heads / tp) per-rank cost and the history-first context resize
    # (kv_cache_manager_v2.py). Passed by the KV-cache creator to this model's draft manager and its sizing.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - draft_pool_fixes: standalone-drafter pool per-rank cost and
    # history-first resize; pool sizing happens in the KV cache creator before the model serves.
    draft_pool_fixes: bool = False
    # DFlash / DSpark draft KV manager: reserve the drafter's block width per generation step and keep page 0 as an
    # unowned guard page, so drafter writes through unallocated block-table entries cannot land in another request's
    # page (kv_cache_manager_v2.py). Passed by the KV-cache creator to this model's draft manager and its sizing.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - draft_kv_reserve_guard: reserve the drafter's block width and
    # keep page 0 as a guard page; page allocation is the cache manager's.
    draft_kv_reserve_guard: bool = False
    # A separate draft KV cache manager (KVCacheManagerV2) skips a decode-only block-table copy whose destination,
    # copied rows and those rows' page indices equal the previous copy's (the standalone DSpark drafter's table is
    # unchanged on most decode steps).
    # MV2-EXCEPTION(modelcore): engine KV cache manager - skip_unchanged_draft_block_offsets: the draft cache manager
    # skips an unchanged block-table copy (and the engine gives graph metadata a private buffer pool); the copy is the
    # manager's.
    skip_unchanged_draft_block_offsets: bool = False
    # With skip_unchanged_draft_block_offsets: a decode-only draft block-table copy whose rows changed in a few page
    # indices (the drafter's sliding window) rewrites the rows with one host-to-device row copy instead of the copy
    # kernel.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - patch_unchanged_draft_block_offsets: a draft block-table copy
    # that changed in a few pages is patched with one host row copy; the copy is the manager's.
    patch_unchanged_draft_block_offsets: bool = False
    # A non-blocking request fetch skips batch_wait_timeout_ms while the executor already holds context work for its
    # next step (a waiting request that is not generation-only, or an active request still in CONTEXT_INIT): the
    # wait then only delays that step. Read by this model's executor at construction; kill switch
    # TRTLLM_DISABLE_CTX_BATCH_WAIT_SKIP=1.
    # MV2-EXCEPTION(modelcore): engine executor loop - ctx_batch_wait_skip: skips batch_wait_timeout_ms while context
    # work is pending; request fetching is the executor's.
    ctx_batch_wait_skip: bool = False
    # Post-launch admission on an attention-DP disaggregated generation server: build fetched generation-only
    # requests and prepare their gen-init resources after the step's forward is launched
    # (PyExecutor._init_postlaunch_admit). Kill switch TRTLLM_DISABLE_POSTLAUNCH_ADMISSION=1.
    # MV2-EXCEPTION(modelcore): engine executor loop - postlaunch_admission: builds admitted generation-only requests
    # after the forward launch on attention-DP disagg generation servers; admission is the executor's.
    postlaunch_admission: bool = False
    # Time the executor (per-request perf metrics, the iteration log's device step) with %globaltimer stamps
    # recorded on a follower stream instead of timed CUDA events, whose record waits for the stream to drain
    # (perf_metrics_manager.GpuTimestamp). Read by this model's executor at construction; kill switch
    # TRTLLM_DISABLE_GPU_TIMESTAMPS=1.
    # MV2-EXCEPTION(modelcore): engine executor loop - gpu_timestamps: executor timing with %globaltimer stamps instead
    # of CUDA events; perf metrics are recorded by the executor.
    gpu_timestamps: bool = False
    # Re-probe the stored prefix of waiting first-chunk requests so a store that leases looked-up keys keeps it
    # (attention DP with a loading KV connector only). Passed to the KV cache manager V2 scheduler;
    # TLLM_STORE_LEASE_TOUCH=1 / 0 turns it on / off either way. Needs a connector whose probe_num_matched_tokens
    # renews the store's leases; inert otherwise.
    # MV2-EXCEPTION(modelcore): engine scheduler - store_lease_touch: re-probes waiting first chunks' stored prefix so a
    # leasing KV store keeps it; the KV cache manager V2 scheduler owns the probe.
    store_lease_touch: bool = False
    # On a disaggregated context worker, a started context-only request stays a preemption victim, and the victim is
    # the eligible request with the least prefill progress. Passed to the KV cache manager V2 scheduler;
    # TLLM_V2_CTX_ONLY_PREEMPTION and TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS (1 / 0) override either way.
    # MV2-EXCEPTION(modelcore): engine scheduler - ctx_only_preemption: on a disagg context worker, started context-only
    # requests stay victims and the least-progress one is preempted; victim choice is the scheduler's.
    ctx_only_preemption: bool = False
    # Shortest-uncached-first aging (from arrival: 600 passes or 120 s, one aged slot) and protection of started
    # context requests from first-chunk preemption. Passed to the KV cache manager V2 scheduler;
    # TLLM_CTX_SRPT_MAX_WAIT_PASSES sets it either way (0 turns it off).
    # MV2-EXCEPTION(modelcore): engine scheduler - ctx_srpt_aging: shortest-uncached-first aging and started-request
    # protection; context ordering is the scheduler's.
    ctx_srpt_aging: bool = False
    # Replay a failed first context chunk's outcome (SKIP or preemption) while the pool's page counts are unchanged,
    # instead of a real attempt every pass (chunked prefill only). Passed to the KV cache manager V2 scheduler;
    # TRTLLM_CTX_OOP_RETRY_GATE=1 / 0 turns it on / off either way.
    # MV2-EXCEPTION(modelcore): engine scheduler - ctx_oop_retry_gate: replays a failed first chunk's outcome while pool
    # page counts are unchanged; admission retries are the scheduler's.
    ctx_oop_retry_gate: bool = False
    # Decoder-tail batching bounds on an attention-DP disaggregated context server (None: CtxDecoderHoldPolicy());
    # read once, when the executor installs the batcher.
    # MV2-EXCEPTION(modelcore): engine scheduler - ctx_decoder_hold: how many final-window rows a context pass holds to
    # the next, how often per request, and whether under forced chunking; context chunking is the scheduler's.
    ctx_decoder_hold: Optional[CtxDecoderHoldPolicy] = None
    # The two ranks of an attention-DP disaggregated context server run the pair of their next passes of closest cost
    # (scheduler/ctx_pass_pairing.py). Read once, when the executor installs the pairer.
    # MV2-EXCEPTION(modelcore): engine scheduler - ctx_pass_pairing: which waiting context requests a pass runs;
    # context ordering is the scheduler's.
    ctx_pass_pairing: bool = False
    # On a disaggregated context server (overlap loop, KV cache manager V2), a finished context-only request's KV
    # close runs after the next forward is enqueued; pages return an iteration later or on a retried allocation.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - defer_context_only_release: defers finished context-only
    # requests' KV close past the next forward launch on a disagg context server; page release is the manager's.
    defer_context_only_release: bool = False
    # TLLM_V2_GEN_HOST_CPP overrides the model default at scheduler construction.
    # MV2-EXCEPTION(modelcore): engine scheduler - native_generation_admission: the V2 scheduler
    # admits a prefix of single-beam generation requests within its token and request budgets.
    native_generation_admission: bool = field(default=False, kw_only=True)
    # The KV cache manager V2 runs probe_reuse and resizes that need no new block with the GIL held when its API lock
    # is free, instead of releasing the GIL (set on this model's managers at construction); kill switch
    # TRTLLM_KVCM2_DISABLE_GIL_FASTPATH=1.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - kv_cache_gil_fast_path: probe_reuse / no-alloc resize run with
    # the GIL held when the manager lock is free; the manager's locking is engine-owned.
    kv_cache_gil_fast_path: bool = False
    # The V2 manager owns the page tables and bounds copies by the live and previously active blocks.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - limit_per_layer_block_offsets
    limit_per_layer_block_offsets: bool = field(default=False, kw_only=True)
    # Generation-only requests a disaggregated generation worker admits beyond max_batch_size so their KV lands while
    # the batch decodes (disagg_gen_prefetch.py; where it applies). Read by the engine before any pool is sized;
    # TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS overrides it.
    # MV2-EXCEPTION(modelcore): engine scheduler - disagg_gen_prefetch_requests: extra generation-only admissions beyond
    # max_batch_size so KV lands while decoding; read before any pool is sized.
    disagg_gen_prefetch_requests: int = 0
    # Reuse overlap slots. Outside the declared shape, only an explicit count enables prefetch.
    # MV2-EXCEPTION(modelcore): engine scheduler - disagg_gen_overlap_prefetch: the engine sizes
    # the pools before the executor checks the model's default and transfer eligibility.
    disagg_gen_overlap_prefetch: Optional[OverlapPrefetch] = field(default=None, kw_only=True)
    # An attention-DP disagg generation server decodes at most its largest decode CUDA graph's batch per step when that
    # graph holds fewer requests than max_batch_size and its step tokens fit max_num_tokens; max_batch_size then sizes
    # only the resident requests, so requests still receiving KV hold seats without decode rows. Running requests keep
    # their rows ahead of newly ready ones.
    # MV2-EXCEPTION(modelcore): engine scheduler - decode_batch_at_graph_cap: the per-step request budget of a
    # generation server, below its resident requests; scheduling is the scheduler's.
    decode_batch_at_graph_cap: bool = False
    # N > 1: an attention-DP disagg generation server joins received requests on every N-th pass, the same on all ranks.
    # MV2-EXCEPTION(modelcore): engine scheduler - disagg_gen_join_every: scheduling is the executor's.
    disagg_gen_join_every: int = 0
    # A disaggregated generation server whose MPI TP group shares every request (no attention DP, PP or CP; KV cache
    # manager V2) agrees through int64 votes. A cancellation round that has nothing to cancel, and an admission that one
    # rank leaves empty, skip their exchanges of request IDs. When a pass only continues its one running request on an
    # idle receive group, the cancellation vote also agrees that the pass admits no receive. A candidate that comes
    # later waits for the next pass. A receive group not agreed idle yet becomes idle in that vote when a second vote
    # confirms that every rank still gives the same idle snapshot. Read once, when the executor is built.
    # MV2-EXCEPTION(modelcore): engine executor loop - disagg_gen_compact_votes: the collectives of the TP group's
    # cancellation and admission agreements; the agreements are the executor's.
    disagg_gen_compact_votes: bool = False
    # A disaggregated generation worker's KV cache manager V2 with no tier below GPU reserves each admitted
    # generation-only request's completion headroom (and frees a failed admission's matched pages). The KV cache
    # creator passes it to the target manager; TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION=1 / 0 overrides it either way.
    # When GUARANTEED_NO_EVICT's completion ledger is in effect, it supersedes this reservation.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - disagg_gen_completion_reservation: a generation worker with no
    # lower tier reserves completion headroom per admitted request.
    disagg_gen_completion_reservation: bool = False
    # Pin the executor thread to this many dedicated physical cores on its GPU's NUMA node (host_stall.py; 0: no pin).
    # Read at executor loop entry, and once the model is loaded, where a pin keeps the executor's result host waits
    # spinning (host_completion.py); TRTLLM_EXECUTOR_THREAD_PIN_CORES overrides it either way.
    # MV2-EXCEPTION(modelcore): engine executor loop - executor_thread_pin_cores: pins the executor thread to N cores on
    # its GPU's NUMA node; host threading is the executor's.
    executor_thread_pin_cores: int = 0
    # Write KV to peers whose pools export fabric handles with batched copy-engine copies instead of one transfer
    # agent operation per fragment (disaggregation/native/fabric_writer.py). Applied before the KV cache transceiver
    # is created, so the context and generation workers of the model agree; TRTLLM_KV_FABRIC_WRITE overrides it.
    # MV2-EXCEPTION(modelcore): engine KV transfer - kv_fabric_write: batched copy-engine KV writes to fabric peers;
    # both disagg sides must agree before the transceiver is built.
    kv_fabric_write: bool = False
    # The transfer agent's bounce buffer scatters received KV on the execution stream, between forwards, the copy
    # engines scatter where no order stream is registered, and its private copy streams take the default priority
    # (agent_bounce_params scatter_on_order_stream=1, scatter_copy_engine=1, copy_stream_priority=default). Applied
    # before the transfer agent is created; agent_bounce_params and the TRTLLM_NIXL_BOUNCE_* variables override it.
    # MV2-EXCEPTION(modelcore): engine KV transfer - bounce_scatter_on_order_stream: NIXL bounce scatter on the
    # execution stream / copy engine / default priority; applied before the transfer agent is created.
    bounce_scatter_on_order_stream: bool = False
    # Prefill CUDA graph token buckets the model adds to the configured capture list (breakable backend only; each
    # one at most the engine's capturable ceiling). They extend a configured list and never start prefill graphs on
    # their own: an empty configured list stays empty. Applied once by the engine (apply_prefill_capture_hooks).
    # MV2-EXCEPTION(modelcore): engine executor (CUDA graph capture) - prefill_capture_extra_num_tokens: model buckets
    # added to the breakable prefill capture list; the capture list is the engine's.
    prefill_capture_extra_num_tokens: Tuple[int, ...] = ()
    # The extra buckets join only a configured list whose top bucket is at least this. A shorter list would otherwise
    # pad every step between its top bucket and the first extra one up to that extra bucket; such a list keeps its
    # own buckets and the engine logs a warning.
    # MV2-EXCEPTION(modelcore): engine executor (CUDA graph capture) - prefill_capture_extra_min_top: extra buckets join
    # only a list whose top bucket reaches this; guards padding for short lists.
    prefill_capture_extra_min_top: int = 0
    # Cap on the final breakable prefill capture list (None: no cap).
    # MV2-EXCEPTION(modelcore): engine executor (CUDA graph capture) - prefill_capture_max_num_tokens: cap on the final
    # breakable prefill capture list.
    prefill_capture_max_num_tokens: Optional[int] = None
    # Called with the model after the engine releases that model's breakable prefill graphs
    # (DecoderRunner._release_decoder_graphs), so state the model instance keeps per captured graph (the addresses a
    # captured producer baked) ends with the graphs. The engine releases them, among other times, between the
    # KV-estimation executor and the final one, which recaptures on a new KV pool and new metadata.
    # MV2-EXCEPTION(modelcore): engine executor (graph lifecycle) - prefill_graphs_released: the engine tells the model
    # it released its prefill graphs so per-graph model state ends with them; only the engine knows when.
    prefill_graphs_released: Optional[Callable[[Any], None]] = None
    # A subclass of the attention backend class the engine resolves for the model (``attn_backend`` and the model's
    # sparse attention parameters); the engine uses this subclass instead, and with it the subclass's metadata class
    # (resolve_attention_backend rejects a class that is not a subclass). None keeps the resolved class.
    attention_backend_cls: Optional[type] = None
    # A subclass of RequestBroadcaster built instead of the stock broadcaster
    # (PyExecutor rejects a class that is not a subclass). None keeps the stock class.
    request_broadcaster_cls: Optional[type] = None
    # A subclass of ConversationAwareADPRouter built when conversation affinity is enabled
    # (PyExecutor rejects a class that is not a subclass). None keeps the stock class.
    conversation_adp_router_cls: Optional[type] = None
    dflash_policy: DFlashRuntimePolicy = DFlashRuntimePolicy()

    def __post_init__(self) -> None:
        if self.scheduler_failure_vote_every < 64:
            raise ValueError(
                f"scheduler_failure_vote_every must be at least 64, got {self.scheduler_failure_vote_every}"
            )
        if self.disagg_gen_join_every < 0:
            raise ValueError(
                f"disagg_gen_join_every must be at least 0, got {self.disagg_gen_join_every}"
            )
        if (
            self.iteration_stats_mem_refresh_s is not None
            and self.iteration_stats_mem_refresh_s <= 0
        ):
            raise ValueError(
                "iteration_stats_mem_refresh_s must be positive, got "
                f"{self.iteration_stats_mem_refresh_s}"
            )

    @property
    def skips_unchanged_metadata_uploads(self) -> bool:
        """Whether a hook skips uploads into graph metadata buffers that already hold the values.

        Such a skip is sound only while no other engine writes those buffers, so the engine
        then gives its CUDA graph metadata a buffer pool of its own.
        """
        return (
            self.skip_unchanged_h2d
            or self.msa.skip_unchanged_block_offsets
            or self.qsa.steady_decode
            or self.skip_unchanged_draft_block_offsets
        )


DEFAULT_RUNTIME_HOOKS = RuntimeHooks()


def class_runtime_hooks(target: Optional[type]) -> RuntimeHooks:
    """Return the hooks available before the loader creates a target instance."""
    hooks = getattr(target, "runtime_hooks", None)
    return hooks if isinstance(hooks, RuntimeHooks) else DEFAULT_RUNTIME_HOOKS


def runtime_hooks_of(model: object) -> RuntimeHooks:
    """The hooks ``model`` declares, or the all-off default when it declares none.

    Declaring hooks is optional for every model class, so absence is the common
    case and means the default.
    """
    hooks = getattr(model, "runtime_hooks", None)
    if hooks is None:
        return DEFAULT_RUNTIME_HOOKS
    if not isinstance(hooks, RuntimeHooks):
        raise TypeError(
            f"{type(model).__name__}.runtime_hooks must be a RuntimeHooks, got {type(hooks).__name__}"
        )
    return hooks


def apply_prefill_capture_hooks(
    kept: Sequence[int], hooks: RuntimeHooks, *, max_num_tokens: int, breakable: bool
) -> Tuple[List[int], List[int], List[int]]:
    """The prefill capture list after a model's hooks: ``(final, added, dropped)``.

    ``kept`` is the engine's filtered list. On the breakable backend (any other backend keeps ``kept``),
    ``prefill_capture_extra_num_tokens`` entries in (0, ``max_num_tokens``] join a non-empty ``kept`` whose top bucket
    is at least ``prefill_capture_extra_min_top`` (``added`` lists the new ones; a shorter list gets none and a
    warning); then every entry above ``prefill_capture_max_num_tokens`` is removed (``dropped``). ``final`` is sorted
    ascending and deduplicated.
    """
    final = sorted({int(n) for n in kept})
    added: List[int] = []
    if not breakable:
        return final, added, []
    if (
        final
        and hooks.prefill_capture_extra_num_tokens
        and final[-1] < hooks.prefill_capture_extra_min_top
    ):
        from tensorrt_llm.logger import logger

        logger.warning(
            f"Prefill CUDA graph capture list tops out at {final[-1]} (< {hooks.prefill_capture_extra_min_top}): "
            f"the model's extra buckets {list(hooks.prefill_capture_extra_num_tokens)} are not added, since every "
            f"step between {final[-1]} and the first of them would pad up to it. List the buckets up to "
            f"{hooks.prefill_capture_extra_min_top} to take them."
        )
    elif final:
        extra = {
            int(n) for n in hooks.prefill_capture_extra_num_tokens if 0 < int(n) <= max_num_tokens
        }
        added = sorted(extra - set(final))
        final = sorted(set(final) | extra)
    cap = hooks.prefill_capture_max_num_tokens
    dropped: List[int] = []
    if cap is not None:
        dropped = [n for n in final if n > cap]
        final = [n for n in final if n <= cap]
        added = [n for n in added if n <= cap]
    return final, added, dropped
