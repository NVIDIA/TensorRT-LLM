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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Protocol, Sequence, Tuple

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.mapping import Mapping

    from .scheduler.adp_ctx_balance import ContextStepCostModel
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
    # A pure context step stages on_update_kv_lens' inputs (each query token's request row and offset, the staged KV
    # lengths) on the pass's first call instead of in prepare(): a step that skips the pass
    # (RuntimeHooks.context_skip_kv_lens_update) never uploads them, and any call still reads this step's values.
    lazy_context_kv_update_inputs: bool = False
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
    # Prefill indexer proxy plan (the max-score fmha_sm100 pass) of a backend that reads these (a model's own MSA
    # backend, RuntimeHooks.sparse_attention). Max-score plans need no split merge, so every option below gives the
    # same score table bits. prefill_proxy_qo_tile: maxscore_qo_tile for a step whose longest planned query span
    # exceeds 128 rows, when the loaded planner accepts it; prefill_proxy_kv_splits is then that plan's num_kv_splits.
    # prefill_proxy_kv_splits_by_rows: ((max_rows, top_split, min_kv_pages_per_split), ...) in ascending max_rows: the
    # first entry covering the step's longest planned query span gives S and F, and the plan takes S halved until
    # ceil(max kv_len / page) / S >= F (down to 1), over every planned request. A span of at most 128 rows takes it
    # under the planner's own tile; a longer span takes it only with the tile.
    prefill_proxy_qo_tile: Optional[int] = None
    prefill_proxy_kv_splits: Optional[int] = None
    prefill_proxy_kv_splits_by_rows: Optional[Tuple[Tuple[int, int, int], ...]] = None
    # Fill the per-request block-id table by slice-copying each request's page-index view instead of
    # building a Python list of the whole padded row (max_seq_len / tokens_per_block entries) first.
    block_ids_from_views: bool = False
    # Expand the sub-page block table on the device inside the forward and invalidate the unused out-cache-loc tail
    # there too, instead of between the decode graphs in prepare(); the tables a forward reads are the same.
    forward_staging: bool = False


@dataclass(frozen=True)
class SparseAttentionClasses:
    """A model's own warmup steps for its sparse attention algorithm, used in place of the engine's. Its attention
    backend and KV cache manager classes are ``RuntimeHooks.attention_backend_cls`` / ``kv_cache_manager_cls``."""

    # Wraps the decoder warmup (``DecoderRunner.warmup``); called with the runner, returns a context manager.
    warmup_scope: Optional[Callable[[Any], Any]] = None
    # Replaces the sparse indexer prewarm the decoder warmup runs (called with the runner and its KV cache manager).
    indexer_prewarm: Optional[Callable[[Any, Any], None]] = None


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
    # reads open, issue_after_prepare, parallel_scatter, in_graph, early_copy, epoch
    # and prologue_op, and can call capture_prologue, quiesce_graph_window and on_graph_replay.
    step_input_pack_factory: Optional[Callable[[torch.device], StepInputPack]] = field(
        default=None, kw_only=True
    )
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
    # With kv_lens_update_once: a step with no generation rows and no chunked generation rows (a pure context step)
    # skips the overlap correction, whose slices are then empty, and its KV-length metadata pass: nothing moved the
    # KV lengths prepare() staged, so the pass would rewrite every buffer with the values prepare() staged.
    context_skip_kv_lens_update: bool = False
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
    # After autotuning, keep the fastest profiled tactic per shape on every
    # tensor-parallel rank, so the ranks capture the same kernels.
    merge_tuned_tactics_across_ranks: bool = False
    # Opt into one-model MTP staging with graph padding and admissions.
    steady_decode_prepare: bool = False
    # Streaming: also emit a response on decoding iterations 2..N, so the first
    # counted text reaches the client one step after the first token instead of
    # one stream interval later (a reasoning parser holds a leading reasoning
    # tag back, so the iteration-1 chunk can carry no content). Emission only;
    # tokens are unchanged. 1 keeps the stock schedule.
    first_content_emit_iters: int = 1
    # On SM107, run FlashInfer's CuTe DSL MXFP8 GEMM above 32 rows at the pinned tuned tactics of
    # custom_ops/mxfp8_cute_pinned_tactics (bitwise the default tactic's output, faster). The GEMM runner does not
    # know the model, so the executor arms the table process-wide when the model opts in.
    mxfp8_pinned_tactics: bool = False
    # After warmup, log every CuTe DSL / Triton compile as a late compile (tensorrt_llm/_torch/late_compile.py).
    late_compile_detect: bool = False
    # Saturate the MSA backend's E4M3 cache writes and dense-decode query cast to +-448, as the CUDA FP8 writers do
    # (bitwise the plain cast for every finite in-range value). Armed process-wide by the executor.
    fp8_saturating_casts: bool = False
    # MiniMax-M3 MSA KV cache: zero the KV pools once at allocation and price the manager's real per-token footprint
    # in the pre-allocation estimate (attention/backends/sparse/minimax_m3/cache_manager.py). Armed process-wide by
    # the KV-cache creator before any sizing.
    msa_kv_cache_fixes: bool = False
    # Hand a context-only request's prompt tokens to LlmRequest as the executor request's int32 array instead of a
    # list (llm_request.py).
    context_token_array: bool = False
    # With context_token_array: every request type takes the int32 path (a disaggregated generation worker's requests
    # are generation-only).
    token_array_all_requests: bool = False
    # On SM107, run the MSA NVFP4 sparse prefill through the fmha_sm100 BF16X / E4M3X fork when it is installed and
    # the geometry matches (attention/backends/fmha/msa_prefill.py). Kill switch TRTLLM_M31_DISABLE_TP2CTX_BF16X.
    msa_prefill_fork: bool = False
    # Reuse the step's MSA indexer proxy max-score buffer across sparse layers (msa_indexer.py). Kill switch
    # TRTLLM_M31_DISABLE_PROXY_MS_REUSE.
    proxy_ms_reuse: bool = False
    # Skip the per-step Philox seed and offset uploads on all-greedy
    # one-model speculative batches (the argmax path never reads them).
    skip_greedy_rng_upload: bool = False
    # Stage the one-model speculative sampler's per-step Philox seed and offset
    # uploads into the step-input pack (pack_step_inputs), or into the steady MTP
    # stager's slab on the steps it prepares, instead of four separate copies.
    pack_spec_rng_uploads: bool = False
    # The one-model speculative step's small per-step uploads: the accepted-draft
    # counts join the step-input pack, and the spec sampler keeps its slot ids in
    # a device buffer it re-uploads only when they change.
    spec_small_h2d: bool = False
    # Skip the per-step accepted-draft-count upload (spec_metadata.num_accepted_draft_tokens is then None). Only for a
    # model whose forward and drafter never read that tensor.
    skip_accepted_draft_upload: bool = False
    # The DFlash / standalone DSpark drafter re-uploads its batch_indices and batch-to-slot map only when they change
    # (steady decode keeps both), instead of copying both every step.
    spec_batch_map_changed_only: bool = False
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
    # Time the iteration log's device step with one timing event per iteration boundary, recorded on a side
    # stream that waits for the current stream, instead of an end and a start event back to back on the
    # current stream (the same instant, with no GPU work between them). The reported step times are unchanged.
    iteration_timing_one_event: bool = False
    # Record the per-request perf-metrics timing events (return_perf_metrics) on a side stream that waits for
    # the current stream, so a timing record does not cost the current stream. The elapsed times are unchanged.
    perf_metrics_timing_side_stream: bool = False
    # The one-model speculative sampler's tail bookkeeping without its no-op launches, bitwise the same outputs
    # (copied to spec_metadata.tail_bookkeep).
    # MV2-EXCEPTION(modelcore): engine executor loop - spec_tail_bookkeep: the engine copies it to
    # SpecMetadata.tail_bookkeep, which the shared one-model speculative sampler reads to drop its no-op tail launches;
    # those sampler methods have no protected seam a model-owned worker could override.
    spec_tail_bookkeep: bool = False
    # Write the context one-hot draft-probability rows with index_fill_ instead of an advanced-index put that
    # synchronizes the host with the GPU (SpecMetadata.context_onehot_index_fill, set by the decoder runner on this
    # model's spec metadata only).
    # MV2-EXCEPTION(modelcore): engine executor loop - context_onehot_index_fill: the engine's input preparation writes
    # the context one-hot draft-prob rows with index_fill_ (no host sync); model code is not on that path.
    context_onehot_index_fill: bool = False
    # The model's DSpark worker draws sampled Markov-head drafts through the installed ancestral block or glue
    # override even when ``use_ancestral_draft_sampling`` is unset (DSparkWorker.enable_ancestral_override, called by
    # the decoder runner on this model's spec worker only). An explicit False keeps it off.
    # MV2-EXCEPTION(modelcore): engine executor loop - dspark_ancestral_override: the engine turns ancestral draft
    # sampling on for the DSpark worker that the shared one-model speculative model builds, which gives the target no
    # worker subclass; it changes the acceptance length, so its load-time switch
    # TRTLLM_DSPARK_DISABLE_ANCESTRAL_OVERRIDE stays.
    dspark_ancestral_override: bool = False
    # MiniMax-M3 MSA metadata preparation.
    msa: MsaRuntimePolicy = MsaRuntimePolicy()
    # Disaggregated generation worker: hold up to max_batch_size generation requests resident and run at most the
    # largest captured decode CUDA graph batch of them per step, in a two-level priority order that pauses long
    # decodes for short ones (pyexecutor/scheduler/resident_decode.py). Engages only when max_batch_size exceeds that
    # forward cap.
    resident_decode_seats: bool = False
    # Attention-DP context server: balance each context step's estimated cost across the ranks. Every rank all-gathers
    # its scheduled context cost under this model and the most expensive rank shortens its started, non-final context
    # chunks toward the next rank's cost (scheduler/adp_ctx_balance.py, PyExecutor._balance_adp_ctx_step).
    adp_ctx_step_cost: Optional[ContextStepCostModel] = None
    # Attention-DP context server: place new context-only requests on the rank with the fewest context tokens left to
    # compute instead of by request count and prompt length (DefaultADPRouter.enable_context_work_routing).
    adp_ctx_work_route: bool = False
    # Device memory, in bytes, the executor leaves outside the PyTorch cap for driver allocations made after
    # setup (streams, events, copy launches of the KV cache manager and transfer agents, CUDA IPC mappings of
    # peer buffers, kernel attribute and module loads), up to the memory free at that point. None keeps the
    # engine's default margin (1 GiB). The KV cache budget does not change.
    torch_mem_safety_margin: Optional[int] = None
    # With long-prefill demotion on (TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS > 0), the
    # KV cache manager V2 scheduler classifies context requests by the prefix cache rather than
    # the router's estimate alone: an estimate above the threshold is checked once against the
    # radix tree (read-only probe), a request that already holds its cache is judged by its exact
    # remainder, and a request ordered as short whose first preparation shows a long remainder is
    # retried after the rest of the iteration. Without demotion it does nothing.
    exact_context_demotion: bool = False
    # Replaces the attention-DP KV-balanced admission's window and planner
    # (attention_dp_config.enable_kv_balanced_admission); None keeps the engine's.
    kv_balanced_admission_planner: Optional[KvBalancedAdmissionPlanner] = None
    # A subclass of the KV cache manager class the engine resolves for the model's own KV cache; the
    # engine builds this subclass instead (KvCacheCreator rejects a class that is not a subclass). A
    # separate draft model's KV cache manager is resolved from the draft model and does not use it.
    # A `MambaHybridCacheManagerV2` subclass for a model whose class declares no recurrent state is
    # built by the attention-only or MLA branch of `_create_kv_cache_manager`; the recurrent-state
    # developer guide says what it then handles itself. None keeps the resolved class.
    kv_cache_manager_cls: Optional[type] = None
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
    # Shortest-uncached-first context scheduling also counts the prompt prefix a KV connector can load when it ranks a
    # first chunk, and charges a store-served first chunk only the tokens its forward computes (context fill). Passed
    # to the KV cache manager V2 scheduler; TLLM_CTX_SHORTEST_FIRST_STORE_AWARE=1 / 0 turns it on / off either way.
    # Needs a connector scheduler that implements probe_num_matched_tokens (and, for context fill, declares
    # loads_async); inert otherwise.
    ctx_store_aware_ranking: bool = False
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
    # The KV cache manager V2 runs probe_reuse and resizes that need no new block with the GIL held when its API lock
    # is free, instead of releasing the GIL (set on this model's managers at construction); kill switch
    # TRTLLM_KVCM2_DISABLE_GIL_FASTPATH=1.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - kv_cache_gil_fast_path: probe_reuse / no-alloc resize run with
    # the GIL held when the manager lock is free; the manager's locking is engine-owned.
    kv_cache_gil_fast_path: bool = False
    # The sampler's top-p renorm in FlashInfer's deterministic mode, so every rank that samples on its own gets
    # bit-identical probs (needed by the fused verify override); set by the engine for this model only.
    top_p_renorm_deterministic: bool = False
    # ADP-ONE: fewer rank-synchronized host exchanges per attention-DP iteration (PyExecutor._agree_adp_exchanges):
    # the disaggregated error and timeout votes ride on the rank-state exchange, the pre-forward first-token gather
    # runs only on steps where a rank has a first-token response, and the CUDA graph padding and graph-shape
    # exchanges become one whenever the padded size repeats. Engaged at loop start only on multi-rank attention DP
    # when every rank requests it; it also fills idle ranks' KV cache stats in the attention-DP iteration stats.
    adp_one: bool = False
    # Generation-only requests a disaggregated generation worker admits beyond max_batch_size so their KV lands while
    # the batch decodes (disagg_gen_prefetch.py; where it applies). Read by the engine before any pool is sized;
    # TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS overrides it.
    # MV2-EXCEPTION(modelcore): engine scheduler - disagg_gen_prefetch_requests: extra generation-only admissions beyond
    # max_batch_size so KV lands while decoding; read before any pool is sized.
    disagg_gen_prefetch_requests: int = 0
    # A disaggregated generation worker's KV cache manager V2 with no tier below GPU reserves each admitted
    # generation-only request's completion headroom (and frees a failed admission's matched pages). The KV cache
    # creator passes it to the target manager; TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION=1 / 0 overrides it either way.
    # When GUARANTEED_NO_EVICT's completion ledger is in effect, it supersedes this reservation.
    # MV2-EXCEPTION(modelcore): engine KV cache manager - disagg_gen_completion_reservation: a generation worker with no
    # lower tier reserves completion headroom per admitted request.
    disagg_gen_completion_reservation: bool = False
    # Pin the executor thread to this many dedicated physical cores on its GPU's NUMA node (host_stall.py; 0: no pin).
    # Read at executor loop entry; TRTLLM_EXECUTOR_THREAD_PIN_CORES overrides it either way.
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

    @property
    def skips_unchanged_metadata_uploads(self) -> bool:
        """Whether a hook skips uploads into graph metadata buffers that already hold the values.

        Such a skip is sound only while no other engine writes those buffers, so the engine
        then gives its CUDA graph metadata a buffer pool of its own.
        """
        return (
            self.skip_unchanged_h2d
            or self.msa.skip_unchanged_block_offsets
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
