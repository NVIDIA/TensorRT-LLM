# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model MTP-Eagle worker of this target: the built-in worker, with this target's sampling
kernels and with the later draft passes of steps with context rows replayed from CUDA graphs.

Sampling and bookkeeping (``TRTLLM_GLM53_SPEC_TAIL=0`` keeps the built-in ones):

- the target logits are gathered over the vocabulary straight into FP32 (``_VocabParallelHead.widened``),
  bit for bit the logits processor's gather and widening;
- an advanced draft step (rejection sampling, a non-greedy batch) draws its tokens with
  ``ops/sampling/draft_sample``: inverse CDF of ``softmax(logits / T)``, the proposal stored in place
  in the slot-indexed draft probabilities. The request's top-k / top-p / min-p filters do not shape the
  proposal; the acceptance below keeps the emitted tokens on the target distribution for any proposal;
- the rejection acceptance reads those slots in place (``ops/sampling/chain_accept``, installed as the
  speculative interface's slot-indexed chain sampling while this worker runs): the stock kernel's
  acceptance decisions bit for bit, its draw after a rejection on many programs per request;
- the logits rows of CUDA-graph padding requests are zeroed in place (``ops/sampling/padding_rows``)
  rather than in a copy of every row;
- the first draft step's rows and the next step's input tokens come from one launch each
  (``ops/spec/draft_rows``), and a generation-only first pass reads the accepted tokens in place
  instead of a concatenation with no context tokens.

The target's distribution itself (``_compute_probs_from_logits``, with the request's filters) and the
target logprobs stay the built-in ones.

Draft pass graphs: the engine replays a generation-only step, worker included, from one CUDA graph per
batch size; a step with context rows runs the worker eagerly. Its first draft pass covers every row of
the step. Before the second pass the built-in loop switches the attention metadata to one generation row
per request, so every later pass launches the same kernels for a given request count. This worker
records them per request count and replays them in each later pass:

- the MTP layer's forward, one graph for all later passes;
- the draft sampling of each later pass (the vocabulary gather, the draw and the draft
  probabilities it stores for the next step's rejection sampling).

In the first pass the generation rows (each request's verified window) attend as in a generation
step too; the MTP layer replays that attention from a graph per request count
(``PrefillTarget``), the context rows' attention stays eager.

The rest of the first pass, the LM head GEMM and the bookkeeping between passes stay the built-in
worker's, so a replayed step launches what the eager step launches. The first step at a request count
runs its passes eagerly, then records them.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Hashable, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.params import MTPIndexShareMetadata
from tensorrt_llm._torch.modules import logits_processor as _logits_processor
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.nccl_window_graph import (
    defer_capture_gc,
    nccl_window_graph_owner,
    release_nccl_window_graph_owner,
)
from tensorrt_llm._torch.speculative import MTPEagleWorker
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.speculative.interface import (
    _RNG_SLOT_SPAN,
    SpecMetadata,
    _watermark_active,
    set_chain_speculative_sampling_slot_override,
)

from .ops.sampling import chain_accept as _chain
from .ops.sampling import draft_sample as _draft
from .ops.sampling.padding_rows import zero_padding_rows
from .ops.spec import draft_rows as _draft_rows

#: ``TRTLLM_GLM53_DRAFT_PASS_GRAPHS=0`` keeps every draft pass of a step with context rows eager.
PASS_GRAPHS_ENV = "TRTLLM_GLM53_DRAFT_PASS_GRAPHS"

#: ``TRTLLM_GLM53_SPEC_TAIL=0`` keeps the built-in target-logits widening, draft sampler, padding-row
#: fill, rejection kernel and draft-loop row bookkeeping.
SPEC_TAIL_ENV = "TRTLLM_GLM53_SPEC_TAIL"

#: The first draft pass's input key that hands the MTP layer the graphs of its generation rows.
GENERATION_GRAPHS_KEY = "generation_graphs"

#: The spec metadata buffers the draft sampling reads; a replay needs each at its captured address.
_SAMPLING_BUFFERS = (
    "request_temperatures",
    "request_top_ks",
    "request_top_ps",
    "request_min_ps",
    "request_seeds",
    "request_offsets",
    "batch_slot_ids",
    "draft_probs",
)


def _address(tensor: Optional[torch.Tensor]) -> int:
    return 0 if tensor is None else tensor.data_ptr()


class PassGraphs:
    """CUDA graphs keyed by everything that fixes their launches, and the buffers that carry each
    replay's inputs and outputs.

    The buffers have ``rows`` rows and live outside the graphs' memory pool, so one graph's replay
    never overwrites the output of another graph that is still to be read.
    """

    def __init__(self) -> None:
        self.rows = 0
        self.graphs: dict[Hashable, torch.cuda.CUDAGraph] = {}
        self._pool = None
        self._buffers: dict[tuple, torch.Tensor] = {}

    def buffer(
        self,
        name: str,
        tail: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        rows: Optional[int] = None,
    ) -> torch.Tensor:
        """The ``[rows, *tail]`` buffer ``name`` of ``dtype`` (``rows`` defaults to the request
        capacity), allocated on first use."""
        rows = self.rows if rows is None else rows
        key = (name, rows, tail, dtype, device)
        buffer = self._buffers.get(key)
        if buffer is None:
            buffer = torch.empty((rows, *tail), dtype=dtype, device=device)
            self._buffers[key] = buffer
        return buffer

    def capture(self, key: Hashable, body: Callable[[], None]) -> None:
        """Record ``body``'s launches on the current stream as the graph of ``key``.

        ``body`` has run eagerly with the same shapes first (JIT compilation, autotuning, lazily
        built workspaces), so the capture builds no persistent state.
        """
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with nccl_window_graph_owner(self._pool), defer_capture_gc():
            graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
            try:
                body()
            finally:
                graph.capture_end()
        self.graphs[key] = graph

    def clear(self, *, release_nccl_window_owners: bool = True) -> None:
        """Release every graph, their memory pool and the buffers."""
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        if release_nccl_window_owners and self._pool is not None:
            release_nccl_window_graph_owner(self._pool)
        self._pool = None
        self._buffers.clear()


class Glm53MTPEagleWorker(MTPEagleWorker):
    """The built-in one-model MTP-Eagle worker with this target's sampling kernels; in a step with
    context rows, the draft passes after the first replay CUDA graphs (see the module docstring).

    Args:
        forward_state_key: the addresses of the cache state the MTP layer's generation forward
            reads besides its inputs (lengths, block tables, its cache pools), from the step's
            attention metadata; a graph replays only where they are unchanged.
    """

    def __init__(
        self,
        spec_config,
        model_config,
        use_separate_draft_kv_cache: bool = False,
        *,
        mapping,
        forward_state_key: Callable[[AttentionMetadata], tuple],
    ) -> None:
        super().__init__(spec_config, model_config, use_separate_draft_kv_cache, mapping=mapping)
        self._pass_graphs = PassGraphs() if os.environ.get(PASS_GRAPHS_ENV, "1") == "1" else None
        self._forward_state_key = forward_state_key
        self._own_tail = os.environ.get(SPEC_TAIL_ENV, "1") == "1"
        # Whether the running step's later passes replay graphs (set by _forward_impl).
        self._graph_passes = False
        # The draft-probability width each sampling graph's eager run published.
        self._probs_last_dim: dict[Hashable, int] = {}

    def clear_blocks_cuda_graph(self, *, release_nccl_window_owners: bool = True) -> None:
        """Release the draft-pass graphs at the engine's teardown of model-owned graphs."""
        if self._pass_graphs is not None:
            self._pass_graphs.clear(release_nccl_window_owners=release_nccl_window_owners)

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        self._graph_passes = self._replays_later_passes(
            attn_metadata, spec_metadata, resource_manager
        )
        # The slot-indexed rejection kernel is a hook of the speculative interface; this worker's
        # stands in only while the worker runs.
        previous = getattr(_spec_interface, "_CHAIN_SPEC_SLOT_OVERRIDE", None)
        if self._own_tail:
            set_chain_speculative_sampling_slot_override(self._chain_accept)
        try:
            return super()._forward_impl(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
                resource_manager,
            )
        finally:
            self._graph_passes = False
            if self._own_tail:
                set_chain_speculative_sampling_slot_override(previous)

    # -- sampling ---------------------------------------------------------------------------------

    def target_logits(
        self, hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
    ) -> torch.Tensor:
        """The built-in worker's FP32 target logits; where they are the plain logits processor's
        over this target's vocabulary-parallel head, the head's gather writes them in FP32 itself."""
        widened = getattr(lm_head, "widened", None)
        if (
            self._own_tail
            and widened is not None
            and type(logits_processor) is LogitsProcessor
            and getattr(_logits_processor, "_LOGITS_WIDEN_OVERRIDE", None) is None
            and (
                spec_metadata is None
                or not self.verifies_on_target_shard
                or not (self._vocab_parallel_argmax or self._samples_sharded_temperature)
            )
        ):
            return widened(hidden_states)
        return super().target_logits(
            hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
        )

    def _takes_draft_sample(self, logits, spec_metadata, batch_size: int, draft_step) -> bool:
        """Whether ``ops/sampling/draft_sample`` serves this advanced draft step: the rejection
        path's per-step form with one row per request, no watermark and no d2t map. Shapes and host
        state only, so a captured graph keeps the decision it was captured with."""
        if not self._own_tail or draft_step is None or not spec_metadata.use_rejection_sampling:
            return False
        if _watermark_active(spec_metadata) or self._d2t is not None:
            return False
        probs = spec_metadata.draft_probs
        slots = spec_metadata.batch_slot_ids
        if probs is None or slots is None or probs.dim() != 3 or probs.stride(2) != 1:
            return False
        if (
            logits.dim() != 2
            or logits.shape[0] != batch_size
            or logits.stride(-1) != 1
            or logits.dtype not in (torch.bfloat16, torch.float32)
        ):
            return False
        vocab = logits.shape[1]
        if vocab > _draft.CHUNK * _draft.MAX_SPLITS or probs.shape[2] < vocab:
            return False
        if not 0 <= draft_step < probs.shape[1] or slots.shape[0] < batch_size:
            return False
        for name, dtype in (
            ("request_temperatures", torch.float32),
            ("request_seeds", torch.int64),
            ("request_offsets", torch.int64),
        ):
            buffer = getattr(spec_metadata, name, None)
            if buffer is None or buffer.dtype != dtype or buffer.shape[0] < batch_size:
                return False
        return slots.dtype == torch.int64

    def advanced_sample_draft(self, logits, spec_metadata, batch_size, draft_step=None):
        if not self._takes_draft_sample(logits, spec_metadata, batch_size, draft_step):
            return super().advanced_sample_draft(
                logits, spec_metadata, batch_size, draft_step=draft_step
            )
        # Before the buffers mark padding requests (dummy row 0, a live request's slot), no row is one.
        dummy_row = spec_metadata.dummy_slot_row if spec_metadata.dummy_slot_row > 0 else -1
        tokens = _draft.draft_sample(
            logits,
            spec_metadata.request_temperatures,
            spec_metadata.request_seeds,
            spec_metadata.request_offsets,
            spec_metadata.rng_draft_slot(draft_step) * _RNG_SLOT_SPAN,
            spec_metadata.batch_slot_ids,
            dummy_row,
            spec_metadata.draft_probs,
            draft_step,
        )
        spec_metadata.draft_probs_last_dim = logits.shape[1]
        return tokens

    def _chain_accept(
        self, draft_buf, slot_ids, num_draft, draft_token_ids, target_probs, seed, offset
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The slot-indexed rejection kernel (``ops/sampling/chain_accept``), or None (the stock
        gather and kernel) for operands it does not take."""
        if not (
            1 <= num_draft <= _chain.MAX_DRAFT
            and target_probs.dim() == 3
            and target_probs.dtype == torch.float32
            and target_probs.is_contiguous()
            and target_probs.shape[1] == num_draft + 1
            and target_probs.shape[2] <= _chain.TILE * _chain.MAX_TILES
            and draft_buf.dim() == 3
            and draft_buf.dtype == torch.float32
            and draft_buf.stride(2) == 1
            and draft_token_ids.dtype == torch.int32
            and draft_token_ids.is_contiguous()
            and all(t.dtype == torch.int64 and t.is_contiguous() for t in (slot_ids, seed, offset))
        ):
            return None
        return _chain.chain_accept(
            draft_buf, slot_ids, num_draft, draft_token_ids, target_probs, seed, offset
        )

    def _zero_padding_rows(
        self,
        logits,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        rows_per_request: int,
        *,
        packed_verify: bool = False,
    ):
        """The built-in zeroing of the CUDA-graph padding requests' logits rows, in place: only
        those rows are written. Their logits feed nothing kept (the padding requests' outputs are
        discarded), so the caller's tensor may hold the zeroed rows."""
        slot_ids = getattr(spec_metadata, "batch_slot_ids", None)
        dummy_slot_row = getattr(spec_metadata, "dummy_slot_row", 0)
        num_gens = batch_size - num_contexts
        if (
            not self._own_tail
            or getattr(_spec_interface, "_CHEAP_PADDING_ROWS", False)
            or getattr(_spec_interface, "_PADDING_FILL_OVERRIDE", None) is not None
            or (packed_verify and spec_metadata.is_ragged_verify)
            or logits.dim() != 2
            or logits.stride(-1) != 1
        ):
            return super()._zero_padding_rows(
                logits,
                spec_metadata,
                num_contexts,
                batch_size,
                rows_per_request,
                packed_verify=packed_verify,
            )
        # The built-in fill's no-op cases: no slots or padding marker yet, or another row layout.
        if (
            slot_ids is None
            or dummy_slot_row <= 0
            or num_gens <= 0
            or logits.shape[0] != num_gens * rows_per_request
        ):
            return logits
        return zero_padding_rows(logits, slot_ids, num_contexts, rows_per_request, dummy_slot_row)

    def _replays_later_passes(
        self, attn_metadata: AttentionMetadata, spec_metadata: SpecMetadata, resource_manager
    ) -> bool:
        """Whether this step's later draft passes replay graphs: an eager step with context rows
        on the plain linear loop of this target (no grammar, SA drafts, d2t map, fused draft head,
        attention DP, watermark, index share or separate draft cache), outside a warmup and a
        capture, on a stream a graph can be captured on."""
        graphs = self._pass_graphs
        if graphs is None or attn_metadata.num_contexts == 0:
            return False
        if (
            spec_metadata.runtime_draft_len < 2
            or spec_metadata.is_warmup
            or spec_metadata.is_cuda_graph
            or torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream().cuda_stream == 0
        ):
            return False
        if (
            self.guided_decoder is not None
            or self.sa_enhancer is not None
            or self._d2t is not None
            or self.draft_head is not None
            or self.fused_draft_head is not None
            or self.spec_decode_fast_paths
            or self._uses_external_shared_target_kv
            or self._draft_takes_kept_rows
        ):
            return False
        if (
            spec_metadata.all_rank_num_tokens is not None
            or _watermark_active(spec_metadata)
            or isinstance(attn_metadata, MTPIndexShareMetadata)
        ):
            return False
        draft_manager = self.get_draft_kv_cache_manager(resource_manager)
        if draft_manager is not None and draft_manager is not attn_metadata.kv_cache_manager:
            return False
        if graphs.rows == 0:
            graphs.rows = int(spec_metadata.max_num_requests)
        return attn_metadata.num_seqs <= graphs.rows

    def prepare_1st_drafter_inputs(
        self,
        input_ids,
        position_ids,
        hidden_states,
        accepted_tokens,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        if self._own_tail and self.is_mtp_eagle and attn_metadata.num_contexts == 0:
            # Without context rows the built-in inputs are the accepted tokens behind an empty
            # concatenation; the draft loop and the MTP layer only read them.
            inputs = {
                "input_ids": accepted_tokens[:, : spec_metadata.runtime_draft_len + 1].flatten(),
                "position_ids": position_ids,
                "hidden_states": hidden_states,
                "attn_metadata": attn_metadata,
                "spec_metadata": spec_metadata,
            }
        else:
            inputs = super().prepare_1st_drafter_inputs(
                input_ids,
                position_ids,
                hidden_states,
                accepted_tokens,
                attn_metadata,
                spec_metadata,
                draft_model,
            )
        if self._graph_passes:
            # The first pass's generation rows (the verified windows) replay their attention from
            # these graphs too (the MTP layer reads the key).
            inputs[GENERATION_GRAPHS_KEY] = self._pass_graphs
        return inputs

    def _step0_gather_ids(
        self,
        seq_lens,
        num_accepted_tokens,
        spec_metadata,
        num_contexts: int,
        num_gens: int,
        runtime_draft_len: int,
        num_ctx_tokens: int,
    ) -> torch.Tensor:
        """The built-in worker's first-step rows (a context request's last prompt row, a
        generation request's last accepted row) from one launch."""
        block = _draft_rows.lanes(spec_metadata.max_num_requests)
        batch_indices = spec_metadata.batch_indices_cuda
        if not (
            self._own_tail
            and num_contexts + num_gens <= block
            and all(
                t.is_cuda and t.dtype == torch.int32 and t.is_contiguous()
                for t in (seq_lens, num_accepted_tokens, batch_indices)
            )
        ):
            return super()._step0_gather_ids(
                seq_lens,
                num_accepted_tokens,
                spec_metadata,
                num_contexts,
                num_gens,
                runtime_draft_len,
                num_ctx_tokens,
            )
        return _draft_rows.step0_rows(
            seq_lens,
            num_accepted_tokens,
            batch_indices,
            num_contexts,
            num_gens,
            runtime_draft_len + 1,
            num_ctx_tokens,
            block,
        )

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """The built-in worker's next-step input tokens (the last accepted token, then the drafts)
        from one launch."""
        block = _draft_rows.lanes(batch_indices_cuda.shape[0])
        if not (
            self._own_tail
            and batch_size <= block
            and accepted_tokens.dtype == next_draft_tokens.dtype == torch.int32
            and accepted_tokens.dim() == next_draft_tokens.dim() == 2
            and accepted_tokens.stride(1) == 1
            and next_draft_tokens.stride(1) == 1
            and next_draft_tokens.shape[0] == batch_size
            and batch_indices_cuda.dtype == num_accepted_tokens.dtype == torch.int32
            and tuple(num_accepted_tokens.shape) == (batch_size,)
        ):
            return super()._prepare_next_new_tokens(
                accepted_tokens,
                next_draft_tokens,
                batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )
        return _draft_rows.next_new_tokens(
            accepted_tokens,
            next_draft_tokens,
            batch_indices_cuda,
            batch_size,
            num_accepted_tokens,
            block,
        )

    def _run_draft_forward(self, draft_model, inputs, spec_metadata, step_idx: int):
        if not self._graph_passes or step_idx == 0:
            return super()._run_draft_forward(draft_model, inputs, spec_metadata, step_idx)
        md = inputs["attn_metadata"]
        input_ids, hidden = inputs["input_ids"], inputs["hidden_states"]
        rows = hidden.shape[0]
        # A later pass: one generation row per request, as the built-in loop leaves the metadata.
        assert md.num_contexts == 0 and rows == md.num_seqs == input_ids.shape[0], (
            f"a later draft pass of {rows} rows on metadata of {md.num_seqs} sequences, "
            f"{md.num_contexts} of them context"
        )
        graphs = self._pass_graphs
        tail = tuple(hidden.shape[1:])
        ids_in = graphs.buffer("input_ids", (), input_ids.dtype, input_ids.device)[:rows]
        hidden_in = graphs.buffer("hidden_in", tail, hidden.dtype, hidden.device)[:rows]
        hidden_out = graphs.buffer("hidden_out", tail, hidden.dtype, hidden.device)[:rows]
        key = ("forward", rows, input_ids.dtype, hidden.dtype, tail, self._forward_state_key(md))
        graph = graphs.graphs.get(key)
        if graph is not None:
            ids_in.copy_(input_ids)
            hidden_in.copy_(hidden)
            graph.replay()
            return hidden_out, None
        out = super()._run_draft_forward(draft_model, inputs, spec_metadata, step_idx)
        run = super()._run_draft_forward
        # The MTP layer has no positional encoding, so the graph reads no positions.
        static = dict(inputs, input_ids=ids_in, hidden_states=hidden_in, position_ids=None)

        def body() -> None:
            hidden_out.copy_(run(draft_model, static, spec_metadata, step_idx)[0])

        graphs.capture(key, body)
        return out

    def sample_draft_tokens(
        self,
        logits,
        spec_metadata,
        batch_size,
        *,
        num_contexts=0,
        draft_step=None,
        mapping_lm_head_tp=None,
        out=None,
        vocab_sharded: Optional[bool] = None,
    ):
        if (
            not self._graph_passes
            or not draft_step
            or num_contexts
            or mapping_lm_head_tp is not None
            or out is not None
            or vocab_sharded is not None
            or logits.dim() != 2
            or logits.shape[0] != batch_size
        ):
            return super().sample_draft_tokens(
                logits,
                spec_metadata,
                batch_size,
                num_contexts=num_contexts,
                draft_step=draft_step,
                mapping_lm_head_tp=mapping_lm_head_tp,
                out=out,
                vocab_sharded=vocab_sharded,
            )
        graphs = self._pass_graphs
        width = logits.shape[-1]
        logits_in = graphs.buffer("logits", (width,), logits.dtype, logits.device)[:batch_size]
        tokens_out = graphs.buffer(f"tokens{draft_step}", (), torch.int32, logits.device)[
            :batch_size
        ]
        advanced = spec_metadata.wants_advanced_draft_sampling
        key = (
            "sample",
            batch_size,
            draft_step,
            logits.dtype,
            width,
            advanced,
            spec_metadata.is_all_greedy_sample,
            spec_metadata.advanced_sampling_mode,
            spec_metadata.dummy_slot_row,
            tuple(_address(getattr(spec_metadata, name, None)) for name in _SAMPLING_BUFFERS),
        )
        graph = graphs.graphs.get(key)
        if graph is not None:
            logits_in.copy_(logits)
            graph.replay()
            if advanced:
                # The host width the eager draw publishes for the next step's acceptance.
                spec_metadata.draft_probs_last_dim = self._probs_last_dim[key]
            return tokens_out
        tokens = super().sample_draft_tokens(
            logits, spec_metadata, batch_size, draft_step=draft_step
        )
        self._probs_last_dim[key] = spec_metadata.draft_probs_last_dim
        sample = super().sample_draft_tokens

        def body() -> None:
            tokens_out.copy_(sample(logits_in, spec_metadata, batch_size, draft_step=draft_step))

        graphs.capture(key, body)
        return tokens


def build_spec_worker(
    spec_config,
    model_config,
    mapping,
    *,
    use_separate_draft_kv_cache: bool,
    forward_state_key: Callable[[AttentionMetadata], tuple],
    fallback: Callable[[], Any],
) -> Any:
    """This target's worker for one-model MTP-Eagle with linear drafts, ``fallback()`` otherwise."""
    mode = spec_config.spec_dec_mode
    if not mode.is_mtp_eagle_one_model() or getattr(spec_config, "use_dynamic_tree", False):
        return fallback()
    return Glm53MTPEagleWorker(
        spec_config,
        model_config,
        use_separate_draft_kv_cache,
        mapping=mapping,
        forward_state_key=forward_state_key,
    )
