# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model MTP-Eagle worker of this target: the built-in worker, with the later draft passes
of steps with context rows replayed from CUDA graphs.

The engine replays a generation-only step, worker included, from one CUDA graph per batch size; a
step with context rows runs the worker eagerly. Its first draft pass covers every row of the step.
Before the second pass the built-in loop switches the attention metadata to one generation row per
request, so every later pass launches the same kernels for a given request count. This worker
records them per request count and replays them in each later pass:

- the MTP layer's forward, one graph for all later passes;
- the draft sampling of each later pass (the vocabulary gather, the draw and the draft
  probabilities it stores for the next step's rejection sampling).

In the first pass the generation rows (each request's verified window) attend as in a generation
step too; the MTP layer replays that attention from a graph per request count
(``PrefillTarget``), the context rows' attention stays eager.

The acceptance, the rest of the first pass, the LM head GEMM and the bookkeeping between passes
stay the built-in worker's, so a replayed step launches what the eager step launches. The first
step at a request count runs its passes eagerly, then records them.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Hashable, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.params import MTPIndexShareMetadata
from tensorrt_llm._torch.nccl_window_graph import (
    defer_capture_gc,
    nccl_window_graph_owner,
    release_nccl_window_graph_owner,
)
from tensorrt_llm._torch.speculative import MTPEagleWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata, _watermark_active

#: ``TRTLLM_GLM53_DRAFT_PASS_GRAPHS=0`` keeps every draft pass of a step with context rows eager.
PASS_GRAPHS_ENV = "TRTLLM_GLM53_DRAFT_PASS_GRAPHS"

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
    """The built-in one-model MTP-Eagle worker; in a step with context rows, the draft passes after
    the first replay CUDA graphs (see the module docstring).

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
