# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture request-local Q after the decoder applies normalization and positional encoding."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from itertools import repeat
from operator import attrgetter, is_
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch.utils.weak import WeakIdKeyDictionary

from tensorrt_llm._utils import current_cuda_stream, wait_event

from ...attention.backends.interface import AttentionInputType
from ...host_completion import host_completion_event
from ...pyexecutor import device_copy
from ...pyexecutor.ced_replay import encoder_replay_tokens
from ...pyexecutor.resource_manager import cache_keeps_recurrent_state
from ...utils import get_model_extra_attrs
from ..buffers import KVCCBuffers, use_buffers
from .attention_sources import QueryKey, QueryPhase, QuerySource, resolve_query_sources
from .query_kernels import QueryBufferView

if TYPE_CHECKING:
    from ...attention.backends.interface import AttentionMetadata
    from ...pyexecutor.llm_request import LlmRequest
    from ...pyexecutor.model_engine import ModelEngine
    from ...pyexecutor.scheduler import ScheduledRequests


_CONTEXT_MODES = QueryPhase.CONTEXT | QueryPhase.CONTEXT_CHUNK


class QueryBatch(NamedTuple):
    """Borrowed fields with a common request index and native storage layouts.

    rows: Map (layer, field) to [slot, ring row, local head, stored element].
    indices: int32 [available requests, 4] on the same device. Each entry contains
        (request index, slot, first ring row, length). Respect each tensor's strides.
    """

    rows: dict[QueryKey, torch.Tensor]
    indices: torch.Tensor


# Request state is indexed by executor slot. Write spans follow the packed attention order.
_REQUEST_STATE = np.dtype(
    [
        (name, np.int64)
        for name in (
            "prompt_len",
            "prompt_rows",
            "prompt_end",
            "chunk_step",
            "decode_step",
            "window_end",
            "accepted_tokens",
        )
    ]
)
# Logical destinations remain 64-bit until the ring maps them to a physical index.
_COPY_SPAN = np.dtype(
    [(name, np.int64) for name in ("slot", "source_row", "dest_row", "row_count", "decode_step")]
)
# Full spans, packed context size, total rows, and any shorter projections.
_CopyPlan = tuple[np.ndarray, int, int, dict[int, np.ndarray]]


def _checked_prompt_end(select: Callable[[LlmRequest], int], request: LlmRequest) -> int:
    """Only a policy-defined boundary can disagree with the executor's prompt length."""
    end = select(request)
    if not isinstance(end, int) or not 0 < end <= request.prompt_len:
        raise ValueError("Query window end must be inside the current prefill")
    return end


def _request_column(requests, name, dtype=np.int64):
    """Read a scheduler column without running a Python callback for every request."""
    return np.fromiter(map(attrgetter(name), requests), dtype=dtype, count=len(requests))


@dataclass(eq=False)
class QueryCapture:
    """Capture native Q for one KVCC policy.

    KVCC resolves local sources and allocates the windows once per binding.
    At dispatch, prepare_batch selects the requests. Attention calls record for each field.
    commit_step applies sampler results before the policy calls read().
    """

    layers: tuple[int, ...]
    width: int
    phases: QueryPhase = QueryPhase.CONTEXT
    end: Callable[[LlmRequest], int] | None = None
    fields: tuple[str, ...] = ("q",)
    recompute_on_reuse: bool = False
    should_capture: Callable[[LlmRequest, QueryPhase, int], bool] | None = None

    _subscriptions: ExitStack | None = field(init=False, default=None, repr=False)
    _sources: dict[QueryKey, QuerySource] | None = field(init=False, default=None, repr=False)
    _local_phases: QueryPhase = field(init=False, default=QueryPhase(0), repr=False)
    requires_prompt_recomputation: bool = field(init=False, default=False, repr=False)

    def recompute_tail(self, request: LlmRequest) -> int:
        """Request all rows from the start of the window through the end of the prompt."""
        if request.is_generation_only_request:
            return 0
        end = _checked_prompt_end(self.end, request) if self.end is not None else request.prompt_len
        return request.prompt_len - max(0, end - self.width)

    def initialize(self, model_engine: ModelEngine, *, is_disagg: bool) -> None:
        """Validate capture once during KVCC initialization, before KV pool allocation."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        from ...pyexecutor.config_utils import configured_disagg_role

        layers, fields, phases = self.layers, self.fields, self.phases
        if self.width <= 0 or min(layers, default=-1) < 0 or len(set(layers)) != len(layers):
            raise ValueError("Query capture needs a positive width and distinct layers")
        if (
            not fields
            or len(set(fields)) != len(fields)
            or not all(isinstance(f, str) and f for f in fields)
        ):
            raise ValueError("Query capture needs distinct nonempty field names")
        if not isinstance(phases, QueryPhase) or not phases:
            raise ValueError("Select at least one query phase")
        if _CONTEXT_MODES in phases:
            raise ValueError("Choose either a prompt window or a window for each chunk")
        if phases != QueryPhase.CONTEXT and self.end is not None:
            raise ValueError("A rolling query window cannot have a fixed prefill boundary")
        if not isinstance(self.recompute_on_reuse, bool):
            raise ValueError("recompute_on_reuse must be a bool")
        if self.recompute_on_reuse and phases == QueryPhase.GENERATION:
            raise ValueError("Recomputing a prompt window requires context capture")

        args, mapping = model_engine.llm_args, model_engine.mapping
        role = configured_disagg_role(args) if is_disagg else None
        if role:
            phases &= _CONTEXT_MODES if role == "context" else QueryPhase.GENERATION
        self.requires_prompt_recomputation = self.recompute_on_reuse and bool(
            phases & _CONTEXT_MODES
        )
        if not phases:
            return

        # A generation window needs a single sequence and a linear accepted prefix.
        generation = QueryPhase.GENERATION in phases
        decoding = model_engine.spec_config if generation else None
        supported = (
            mapping.cp_size == mapping.helix_repurposed_cp_size == 1
            and args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
            and args.torch_compile_config is None
            and (not generation or args.max_beam_width == 1)
        )
        if decoding is not None:
            mode = decoding.spec_dec_mode
            supported = (
                supported
                and decoding.is_linear_tree
                and not getattr(decoding, "use_dynamic_tree", False)
                and (
                    mode.is_mtp_one_model()
                    or mode.is_eagle3_one_model()
                    or mode.is_draft_target_one_model()
                )
            )
        if not supported:
            if self.requires_prompt_recomputation:
                raise ValueError("This deployment cannot recompute the requested query window")
            return

        self._role_from_request = is_disagg and not role
        self._local_phases = phases
        self._verification_width = decoding.tokens_per_gen_step if decoding is not None else 0
        # Distributed workers must resolve under KVCC's collective bind vote.
        if mapping.world_size == 1:
            self._sources = self._resolve_local_sources(model_engine.model, layers)

    def _resolve_local_sources(self, model, layers) -> dict[QueryKey, QuerySource]:
        return resolve_query_sources(
            model,
            layers,
            self.fields,
            phases=self._local_phases,
            required=self.requires_prompt_recomputation,
        )

    def reserve(
        self, buffers: KVCCBuffers, model_engine: ModelEngine, target, capacity: int
    ) -> None:
        """Declare local Q and indices in the same layout as the policy."""
        if self._local_phases and self._sources is None:
            layers = self.layers
            if model_engine.mapping.pp_size > 1:
                owned = set(target.pp_layers)
                layers = tuple(layer for layer in layers if layer in owned)
            self._sources = self._resolve_local_sources(model_engine.model, layers)
        if not self._sources:
            return
        args = model_engine.llm_args
        generation = QueryPhase.GENERATION in self._local_phases
        overlap = generation and (
            not args.disable_overlap_scheduler or model_engine.mapping.pp_size > 1
        )
        self._ring_size = self.width + int(overlap and not self._verification_width)
        self._inflight_steps = 1 + int(overlap)
        self._rows_per_slot = self._ring_size + self._inflight_steps * self._verification_width
        # A final prompt token can run in a decode graph even for context-only capture.
        graph = model_engine.cuda_graph_runner
        self._graph_writes = None
        if graph is not None and graph.enabled:
            if generation or (
                args.max_beam_width == 1
                and getattr(target, "promotes_final_contexts", True)
                and getattr(target, "context_swa_layer_limit", None) is None
                and not cache_keeps_recurrent_state(target)
                and any(QueryPhase.GENERATION in src.phases for src in self._sources.values())
            ):
                self._graph_writes = WeakIdKeyDictionary()

        tables = 1 + len(self._sources) // len(self.fields)
        buffers.reserve("query_indices", (tables, capacity, 4))
        buffers.reserve("query_host_indices", (2 * self._inflight_steps, capacity, 4), host=True)
        if self._graph_writes is not None:
            buffers.reserve("query_replay", (capacity, 4))

        # Verification and overlap keep both formats live across steps.
        separate_formats = self._inflight_steps > 1 or self._verification_width
        ordered = self.width if generation and self.width > 1 else 0
        rows = capacity * self._rows_per_slot + ordered
        self._has_alternate_dtype = False
        for key, source in self._sources.items():
            heads, dim, native = source.geometry
            dtypes = source.dtypes
            self._has_alternate_dtype |= len(dtypes) > 1
            for dtype in dtypes:
                if dtype == native or separate_formats or dtype.itemsize > native.itemsize:
                    buffers.reserve((key, dtype), (rows, heads, dim), dtype, alignment=16)

    def bind(self, buffers: KVCCBuffers, model_engine: ModelEngine) -> None:
        """Bind the worker's preallocated views before subscribing."""
        sources, self._sources = self._sources, None
        if not sources:
            return
        indices = buffers["query_indices"]
        capacity = indices.size(1)
        self._last_use_events: dict[QueryKey, torch.cuda.Event] = {}
        self._index_staging = deque()
        self._buffers_by_id: list[QueryBufferView] = []
        self._buffers_by_dtype = {}
        self._layer_layouts: dict[int | None, tuple[slice, torch.Tensor]] = {}
        self._slot_by_id: dict[int, int] = {}
        self._context_ids: set[int] = set()
        self._copy_plans = {}
        self._written_fields: dict[int, int] = {}
        self._prompt_fields: set[int] = set()
        # KVCC calls close() on a failed bind, including a failed allocation.
        stack = self._subscriptions = ExitStack()
        self._init_slots(capacity, len(sources))
        self._index_staging.extend(
            (host, host.numpy(), host_completion_event("fence"))
            for host in buffers["query_host_indices"].unbind(0)
        )

        stream = current_cuda_stream()
        self._write_index, *tables = indices.unbind(0)
        self._graph_index = buffers.get("query_replay")
        self._layer_layouts[None] = slice(None), tables[0]
        fields_per_layer = len(self.fields)
        slot_geometry = capacity, self._rows_per_slot, self._ring_size
        for column, (key, source) in enumerate(sources.items()):
            native = buffers[key, source.geometry[2]]
            for dtype in source.dtypes:
                data = buffers.get((key, dtype), native)
                buffer_id = len(self._buffers_by_id)
                view = QueryBufferView(key, column, buffer_id, data, dtype, *slot_geometry)
                self._buffers_by_id.append(view)
                self._buffers_by_dtype[key, dtype] = view
            layer, name = key
            if column % fields_per_layer == 0:
                self._layer_layouts[layer] = (
                    slice(column, column + fields_per_layer),
                    tables[column // fields_per_layer],
                )
            self._last_use_events[key] = (
                stream.record_event(host_completion_event("fence", external=True))
                if self._graph_index is not None and QueryPhase.GENERATION in source.phases
                else stream.record_event()
            )
            source.subscribe(stack, partial(self.record, layer, field=name))
        if self._graph_index is not None:
            graph = model_engine.cuda_graph_runner
            self._graph_index.zero_()
            graph.register_pre_replay_hook(self._prepare_graph_replay)
            stack.callback(graph.unregister_pre_replay_hook, self._prepare_graph_replay)
        model_engine.prepare_query_capture = self.prepare_batch
        stack.callback(setattr, model_engine, "prepare_query_capture", None)

    def _init_slots(self, capacity: int, field_count: int) -> None:
        """Index request state by executor slot, and verification state by in-flight step."""
        self._slot_owners = np.empty(capacity, dtype=object)
        self._request_state = np.zeros(capacity, dtype=_REQUEST_STATE)
        overlap = self._inflight_steps > 1
        # Verification already has staging rows. Snapshot only when the ring can change.
        snapshot = overlap and (self._local_phases & _CONTEXT_MODES or not self._verification_width)
        banks = 2 if snapshot else 1
        # Store step, logical end and contiguous length. Only mixed formats need a buffer ID.
        shape = banks, capacity, field_count, 3 + self._has_alternate_dtype
        self._coverage = np.zeros(shape, dtype=np.int64)
        self._overlap_flags = np.zeros((capacity, 2), dtype=np.uint8) if overlap else None
        if self._verification_width:
            # One step per slot, one available row count per field.
            pending = [("decode_step", int), ("row_count", int, (field_count,))]
            if self._has_alternate_dtype:
                pending.append(("buffer_id", int, (field_count,)))
            self._pending_verification = np.zeros((capacity, self._inflight_steps), dtype=pending)
        # Mixed and split projections can coexist. Verification uses an independent table.
        self._copy_spans = np.empty(
            (len(AttentionInputType) + bool(self._verification_width), capacity), dtype=_COPY_SPAN
        )
        self._uploaded_plan = None, 0
        self._index_stream = self._index_last_use = None
        self._dispatched_batch_id = 0
        self._read_previous_batch = False
        self._graph_rows = 0

    # Dispatch and slot ownership

    def prepare_batch(self, scheduled_batch: ScheduledRequests) -> None:
        """Select at dispatch. A retry without a forward must not consume a step."""
        self._update_coverage()
        self._copy_plans.clear()
        self._uploaded_plan = None, 0
        self._slot_by_id.clear()
        if self._overlap_flags is not None:
            self._overlap_flags.fill(0)
            self._dispatched_batch_id = id(scheduled_batch)
            self._read_previous_batch = False
        # Context occupies packed rows even on a worker sampling decode only.
        contexts = scheduled_batch.context_requests
        self._context_ids.clear()
        self._prompt_fields.clear()
        if contexts:
            self._context_ids.update(map(attrgetter("py_request_id"), contexts))
            if phase := self._local_phases & _CONTEXT_MODES:
                self._select_phase_requests(contexts, phase)
        if QueryPhase.GENERATION in self._local_phases and scheduled_batch.generation_requests:
            self._select_phase_requests(scheduled_batch.generation_requests, QueryPhase.GENERATION)

    def _select_phase_requests(self, requests: Sequence[LlmRequest], phase: QueryPhase) -> None:
        """Select a prompt once, or advance each live request's chunk or decode counter."""
        _, live_requests, slots = self._request_slots(requests, phase=phase)
        if not len(slots):
            return
        generation = phase == QueryPhase.GENERATION
        first = (
            np.equal(self._slot_owners[slots], None)
            if generation
            else _request_column(live_requests, "is_first_context_chunk", bool)
        )
        state = self._request_state
        new_slots, new_requests = slots[first], live_requests[first]
        if len(new_slots):
            self._slot_owners[new_slots] = new_requests
            state[new_slots] = 0
            state["prompt_len"][new_slots] = _request_column(new_requests, "prompt_len")
            self._coverage[0, new_slots] = 0
            if self._verification_width:
                self._pending_verification[new_slots] = 0
        if len(new_slots) != len(slots):
            self._check_slot_owners(live_requests, slots)

        if self._overlap_flags is not None:
            writes_ring = not (generation and self._verification_width)
            self._overlap_flags[slots] = generation, writes_ring
            if writes_ring:
                self._coverage[1, slots] = self._coverage[0, slots]

        # A fixed prompt keeps its first decision. Chunk and decode decisions run each step.
        fixed = phase == QueryPhase.CONTEXT
        if fixed:
            targets, candidates, steps = new_slots, new_requests, None
        else:
            targets, candidates = slots, live_requests
            counter = state["decode_step" if generation else "chunk_step"]
            steps = counter[slots] + 1
            counter[slots] = steps

        selected = True
        if self.should_capture is not None:
            rounds = repeat(1) if steps is None else steps.tolist()
            decisions = map(self.should_capture, candidates, repeat(phase), rounds)
            selected = np.fromiter(decisions, bool, len(targets))

        if generation and self._verification_width:
            banks = steps % self._inflight_steps
            self._pending_verification[slots, banks] = 0
            self._pending_verification["decode_step"][slots, banks] = steps * selected
        elif generation:
            state["window_end"][slots] += selected
        else:
            if fixed:
                end = state["prompt_len"][targets]
                if self.end is not None:
                    boundaries = map(_checked_prompt_end, repeat(self.end), candidates)
                    end = np.fromiter(boundaries, int, len(targets))
                state["prompt_end"][targets] = end
            else:
                self._coverage[0, slots] = 0
                end = _request_column(candidates, "context_chunk_size")
            length = np.minimum(end, self.width) * selected
            state["prompt_rows"][targets] = state["window_end"][targets] = length

        if self.should_capture is not None:
            if fixed:
                selected = state["prompt_rows"][slots] > 0
            live_requests, slots = live_requests[selected], slots[selected]
        self._slot_by_id.update(zip(map(attrgetter("py_request_id"), live_requests), slots))

    def _request_slots(
        self, requests: Sequence[LlmRequest], *, phase: QueryPhase | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map requests to local slots, preserving caller indices across padding and retirement."""
        raw_slots = _request_column(requests, "py_seq_slot", object)
        live = ~_request_column(requests, "is_dummy", bool)
        if phase is None:
            live &= ~_request_column(requests, "py_request_resources_released", bool)
            live &= np.not_equal(raw_slots, None)
        else:
            if self._role_from_request and phase != QueryPhase.GENERATION:
                # A GEN worker can replay a prompt suffix before its first decode.
                live &= ~_request_column(requests, "is_generation_only_request", bool)
            if (np.equal(raw_slots, None) & live).any():
                raise RuntimeError("Query window does not belong to this request or prefill")
        order = live.nonzero()[0]
        items = np.fromiter(requests, object, count=len(requests))
        if len(order) != len(items):
            items, raw_slots = items[order], raw_slots[order]
        slots = raw_slots.astype(np.intp)
        if slots.size and (slots.min() < 0 or slots.max() >= len(self._slot_owners)):
            raise ValueError("Invalid query capture slot")
        if phase is None:
            # A live request can finish or decode without ever producing local Q.
            owned = np.not_equal(self._slot_owners[slots], None)
            if not owned.all():
                return order[owned], items[owned], slots[owned]
        return order, items, slots

    def _check_slot_owners(self, requests: np.ndarray, slots: np.ndarray) -> None:
        if not all(map(is_, self._slot_owners[slots], requests)) or not np.array_equal(
            self._request_state["prompt_len"][slots], _request_column(requests, "prompt_len")
        ):
            raise RuntimeError("Query window does not belong to this request or prefill")

    # Attention writes and CUDA graph replay

    def record(
        self,
        layer: int,
        query: torch.Tensor | None,
        input_type: AttentionInputType = AttentionInputType.mixed,
        *,
        field: str = "q",
    ) -> None:
        """Read the native token-major Q while the producer still owns it."""
        ref = (get_model_extra_attrs() or {}).get("attention_metadata")
        metadata = ref() if ref else None
        if metadata is None or (
            input_type == AttentionInputType.context_only and not metadata.num_contexts
        ):
            return
        graph = metadata.is_cuda_graph
        if graph:
            if self._graph_index is None or metadata.num_contexts or not metadata.num_generations:
                return
        elif query is None or not self._slot_by_id:
            return
        if (graph or query.is_cuda) and torch.cuda.is_current_stream_capturing() != graph:
            return

        key = layer, field
        buffer = self._buffers_by_dtype.get((key, query.dtype)) if query is not None else None
        if buffer is None or not buffer.matches_layout(query):
            if graph:
                # A recapture can omit a field written by the previous graph.
                self._graph_writes.get(metadata, {}).pop(key, None)
            return
        if graph:
            self._graph_writes.setdefault(metadata, {})[key] = buffer, query.size(0)
            # One span per packed request. PP and overlap can reserve many more slots.
            count = min(metadata.num_generations, self._graph_index.size(0))
            buffer.store_rows(query, self._graph_index, self._verification_width or 1, count)
            self._last_use_events[key].record()
            return

        # Snapshot the layout before the runner can reorder either list in place.
        ids, contexts = metadata.request_ids, metadata.num_contexts
        lengths = metadata.prompt_lens if contexts else None
        layout, plan = self._copy_plans.get(input_type, (None, None))
        if layout != (ids, lengths, contexts):
            self._update_coverage()
            plan = self._plan_row_copies(metadata, input_type)
            if plan is None:
                return
            self._copy_plans[input_type] = (ids.copy(), lengths and lengths.copy(), contexts), plan
        self._copy_rows(buffer, query, self._complete_spans(plan, query.size(0)))

    def _prepare_graph_replay(self, graph_key, num_tokens, static_tensors, current_inputs) -> None:
        """Refresh only the destination map. The captured store writes Q directly to its slots."""
        metadata = current_inputs["attn_metadata"]
        fields = self._graph_writes.get(metadata)
        if not fields:
            return
        self._update_coverage()
        plan = self._plan_row_copies(metadata) if self._slot_by_id else None
        spans = plan[0] if plan is not None else self._copy_spans[0, :0]
        stream = current_cuda_stream()
        for buffer, source_rows in fields.values():
            stream.wait_event(self._last_use_events[buffer.key])
            if len(spans):
                written = self._complete_spans(plan, source_rows)
                if written is spans:
                    self._written_fields[buffer.field_column] = buffer.buffer_id
                elif len(written):
                    self._update_coverage(written, {buffer.field_column: buffer.buffer_id})
        self._update_coverage(spans)
        # Clear the previous live prefix exactly once. All other rows stay zero across buckets.
        if self._graph_rows or len(spans):
            self._upload_row_indices(self._graph_index, spans)
            self._graph_rows = len(spans)

    @staticmethod
    def _complete_spans(plan: _CopyPlan, source_rows: int) -> np.ndarray:
        """A short projection must contain all packed context rows and each selected decode span."""
        spans, context_rows, total_rows, short_spans = plan
        if source_rows >= total_rows:
            return spans
        if source_rows < context_rows:
            return spans[:0]
        if source_rows not in short_spans:
            # Spans follow the packed order, so every complete span belongs to a prefix.
            ends = spans["source_row"] + spans["row_count"]
            count = ends.searchsorted(source_rows, side="right")
            short_spans[source_rows] = spans if count == len(spans) else spans[:count]
        return short_spans[source_rows]

    def _plan_row_copies(
        self,
        metadata: AttentionMetadata,
        input_type: AttentionInputType = AttentionInputType.mixed,
    ) -> _CopyPlan | None:
        """Map the packed batch to local rows once for all fields with this layout."""
        request_ids = metadata.request_ids
        prompt_lengths = metadata.prompt_lens or []
        num_contexts = metadata.num_contexts
        if not request_ids or len(prompt_lengths) < num_contexts:
            return None
        if num_contexts:
            context_ids = set(request_ids[:num_contexts])
            if len(context_ids) != num_contexts or not context_ids <= self._context_ids:
                return None
        # A decode graph can also pack the last prompt token.
        if num_contexts != len(self._context_ids) and not self._context_ids.issubset(request_ids):
            return None

        # Preserve the physical offsets of padding and requests the policy skipped.
        start = num_contexts if input_type == AttentionInputType.generation_only else 0
        stop = num_contexts if input_type == AttentionInputType.context_only else len(request_ids)
        packed_ids = request_ids[start:stop]
        packed_slots = np.fromiter(
            map(self._slot_by_id.get, packed_ids, repeat(-1)), np.intp, len(packed_ids)
        )
        selected = (packed_slots >= 0).nonzero()[0]
        slots = packed_slots[selected]
        # Invalidate the old plan before overwriting the table it borrows.
        self._copy_plans.pop(input_type, None)
        spans = self._copy_spans[input_type, : len(slots)]
        spans["slot"] = slots
        context_count = num_contexts - start
        context_rows = 0
        total_rows = len(packed_ids)
        if not context_count and not self._verification_width:
            spans["source_row"], spans["row_count"] = selected, 1
        else:
            counts = np.empty(len(packed_ids), dtype=np.int64)
            counts[:context_count] = prompt_lengths[:context_count]
            if self._verification_width and stop > num_contexts:
                seq_lens = metadata.seq_lens
                if seq_lens is None or seq_lens.is_cuda or len(seq_lens) < stop:
                    return None
                counts[context_count:] = seq_lens.numpy()[num_contexts:stop]
            else:
                counts[context_count:] = 1
            # Even an unselected request contributes to every subsequent source offset.
            if (counts < 0).any():
                raise ValueError("Negative length in packed query rows")
            ends = counts.cumsum()
            total_rows = ends[-1] if len(ends) else 0
            context_rows = ends[context_count - 1] if context_count else 0
            spans["row_count"] = counts[selected]
            spans["source_row"] = ends[selected] - spans["row_count"]

        state = self._request_state
        decode_steps = state["decode_step"][slots]
        spans["decode_step"] = decode_steps
        if self._verification_width:
            counts = spans["row_count"][decode_steps > 0]
            if ((counts > self._verification_width) | (counts == 0)).any():
                raise ValueError("Invalid target verification width")
            spans["dest_row"] = (
                self._ring_size + decode_steps % self._inflight_steps * self._verification_width
            )
        else:
            spans["dest_row"] = state["window_end"][slots] - 1

        if self._context_ids and self._local_phases & _CONTEXT_MODES:
            spans = self._select_prompt_rows(spans, metadata)
        return spans, context_rows, total_rows, {}

    def _select_prompt_rows(self, spans: np.ndarray, metadata: AttentionMetadata) -> np.ndarray:
        """Intersect packed prompt rows with the selected tail. Promoted prompts still have step zero."""
        context = spans["decode_step"] == 0
        slots = spans["slot"][context]
        state = self._request_state
        requests = self._slot_owners[slots]
        chunk_start = _request_column(requests, "context_current_position")
        chunk_size = _request_column(requests, "context_chunk_size")
        chunk_end = chunk_start + chunk_size
        if ((chunk_start < 0) | (chunk_size < 0) | (chunk_end > state["prompt_len"][slots])).any():
            raise ValueError("Context rows outside the query window's prompt")
        packed_rows = spans["row_count"][context]
        replayed = packed_rows != chunk_size
        if replayed.any():
            replay = np.fromiter(map(encoder_replay_tokens, requests[replayed]), int)
            if (packed_rows[replayed] > chunk_size[replayed] + replay).any() or (
                (replay == 0).any() and getattr(metadata, "csa2_replay_query_rows", None) is None
            ):
                raise ValueError("Query plan does not match packed context rows")
        if QueryPhase.CONTEXT_CHUNK in self._local_phases:
            # The decoder may have shortened this chunk after dispatch.
            window_end = chunk_end
            state["prompt_rows"][slots] = state["window_end"][slots] = np.minimum(
                chunk_size, self.width
            )
        else:
            window_end = state["prompt_end"][slots]
        window_start = window_end - state["prompt_rows"][slots]
        packed_start = chunk_end - packed_rows
        first_row = np.maximum(np.maximum(chunk_start, packed_start), window_start)
        spans["source_row"][context] += first_row - packed_start
        spans["dest_row"][context] = first_row - window_start
        spans["row_count"][context] = np.minimum(chunk_end, window_end) - first_row
        return spans[spans["row_count"] > 0]

    def _update_coverage(
        self,
        spans: np.ndarray | None = None,
        fields: dict[int, int] | None = None,
        *,
        verified: bool = False,
    ) -> None:
        """Account for the fields that used one row map. Verification waits for the sampler."""
        if fields is None:
            fields = self._written_fields
        if not fields:
            return
        if spans is None:
            spans = self._uploaded_plan[0]
        complete = not self._has_alternate_dtype and len(fields) == len(self._buffers_by_id)
        columns = slice(None) if complete else list(fields)
        buffer_ids = list(fields.values()) if self._has_alternate_dtype else None
        if self._context_ids:
            self._prompt_fields.update(fields)
        fields.clear()
        if self._verification_width and not verified:
            # A promoted context is final, but a decode waits for the sampler.
            pending = spans
            if self._context_ids:
                decode = spans["decode_step"] != 0
                pending, spans = spans[decode], spans[~decode]
            slots = pending["slot"] if complete else pending["slot"][:, None]
            banks = pending["decode_step"] % self._inflight_steps
            if not complete:
                banks = banks[:, None]
            staged = self._pending_verification
            staged["row_count"][slots, banks, columns] = pending["row_count"][:, None]
            if buffer_ids is not None:
                staged["buffer_id"][slots, banks, columns] = buffer_ids
            if not self._context_ids or not len(spans):
                return

        slots = spans["slot"] if complete else spans["slot"][:, None]
        coverage = self._coverage[0, slots, columns]
        start, count = spans["dest_row"][:, None], spans["row_count"][:, None]
        steps, ends, lengths = coverage.transpose(2, 0, 1)[:3]
        consecutive = ends == start
        if buffer_ids is not None:
            stored = coverage[..., 3]
            consecutive &= stored == buffer_ids
            stored[:] = buffer_ids
        lengths[:] = np.where(consecutive, lengths, 0) + count
        steps[:], ends[:] = spans["decode_step"][:, None], start + count
        self._coverage[0, slots, columns] = coverage

    def _copy_rows(
        self,
        buffer: QueryBufferView,
        query: torch.Tensor,
        spans: np.ndarray,
        *,
        verified: bool = False,
    ) -> None:
        """Share one uploaded row map across the fields of this packed layout."""
        if not len(spans):
            return
        key = buffer.key
        if key not in self._last_use_events:
            raise RuntimeError("Query buffer already in use")
        previous, extent = self._uploaded_plan
        column = buffer.field_column
        if self._context_ids and not verified:
            # The same prompt can appear in a graph and an eager projection.
            if column in self._written_fields:
                self._update_coverage()
            if column in self._prompt_fields or self._has_alternate_dtype:
                coverage = self._coverage[0, spans["slot"], column]
                _, ends, lengths = coverage.T[:3]
                valid = (spans["decode_step"] != 0) | (spans["dest_row"] >= ends)
                if self._has_alternate_dtype and QueryPhase.GENERATION not in self._local_phases:
                    valid &= (lengths == 0) | (coverage[:, 3] == buffer.buffer_id)
                if not valid.all():
                    spans = spans[valid]
                    if not len(spans):
                        return
        event = self._last_use_events[key]
        with use_buffers(event) as stream:
            # Different fields share a write table. On a stream change, wait for its last reader.
            if stream is not self._index_stream and self._index_last_use is not None:
                stream.wait_event(self._index_last_use)
            if spans is not previous:
                self._update_coverage(verified=verified)
                self._upload_row_indices(self._write_index, spans, verified=verified)
                extent = int(spans["row_count"].max())
                self._uploaded_plan = spans, extent
            buffer.store_rows(query, self._write_index, extent, len(spans))
            self._index_stream, self._index_last_use = stream, event
            self._written_fields[column] = buffer.buffer_id

    def _upload_row_indices(self, table: torch.Tensor, indices, *, verified=False) -> torch.Tensor:
        """Stage read indices or packed write spans. Graph replays also consume padding."""
        if isinstance(indices, np.ndarray):
            start = indices["dest_row"]
            if verified or not self._verification_width:
                start = start % self._ring_size
            columns = indices["slot"], indices["source_row"], start, indices["row_count"]
        else:
            columns = indices
        self._index_staging.rotate()
        host, rows, ready = self._index_staging[0]
        wait_event(ready)
        count = len(columns[0])
        active = rows[:count]
        active[:, 0], active[:, 1], active[:, 2], active[:, 3] = columns
        if table is self._graph_index:
            rows[count : self._graph_rows, 3] = 0
            count = max(count, self._graph_rows)
        site = device_copy.CopySite.KVCC_QUERY_INDICES
        if count < table.size(0):
            table = table[:count]
        if count < host.size(0):
            host = host[:count]
        device_copy.copy(site, table, host)
        if device_copy.merges_now(site):
            device_copy.barrier()
        ready.record(current_cuda_stream())
        return table

    # Sampler results and borrowed windows

    def commit_step(
        self, batch: ScheduledRequests | None = None, *, finishing: LlmRequest | None = None
    ) -> None:
        """Publish the sampled batch or a request retiring before the batch callback."""
        if self._subscriptions is None:
            return
        if batch is not None and self._overlap_flags is not None:
            self._read_previous_batch = id(batch) != self._dispatched_batch_id
        self._update_coverage()
        if not self._verification_width:
            return
        if batch is not None:
            requests = batch.generation_requests
        elif finishing is not None and finishing.is_finished:
            requests = (finishing,)
        else:
            return
        if not requests or (accepted := self._accepted_rows(requests)) is None:
            return
        spans, available, buffer_ids = accepted
        complete = buffer_ids is None and available.all()
        for buffer in self._buffers_by_id:
            rows = spans
            if not complete:
                column = buffer.field_column
                valid = available[:, column]
                if buffer_ids is not None:
                    valid = valid & (buffer_ids[:, column] == buffer.buffer_id)
                if not valid.all():
                    rows = spans[valid]
            self._copy_rows(buffer, buffer.flat_rows, rows, verified=True)
        self._update_coverage(verified=True)

    def _accepted_rows(
        self, requests: Sequence[LlmRequest]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
        """Map newly accepted target tokens to their staged Q, preserving gaps from missing rows."""
        _, live_requests, slots = self._request_slots(requests)
        state = self._request_state
        active = np.fromiter(map(is_, self._slot_owners[slots], live_requests), bool, len(slots))
        active &= state["decode_step"][slots] != 0
        if not active.all():
            live_requests, slots = live_requests[active], slots[active]
        if not len(slots):
            return None
        # Prefill produced the first output. EOS can shorten the accepted prefix.
        token_counts = _request_column(live_requests, "max_beam_num_tokens")
        total_accepted = token_counts - state["prompt_len"][slots] - 1
        previously_accepted = state["accepted_tokens"][slots]
        accepted_rows = total_accepted - previously_accepted
        state["accepted_tokens"][slots] = np.maximum(previously_accepted, total_accepted)
        decode_steps = _request_column(live_requests, "py_decoding_iter") - 1
        banks = decode_steps % self._inflight_steps
        staged = self._pending_verification
        pending = staged["decode_step"]
        selected = (
            (accepted_rows > 0) & (decode_steps > 0) & (pending[slots, banks] == decode_steps)
        )
        if not selected.all():
            slots, decode_steps, banks, accepted_rows = (
                v[selected] for v in (slots, decode_steps, banks, accepted_rows)
            )
            if not len(slots):
                return None
        pending[slots, banks] = 0
        state["window_end"][slots] += accepted_rows
        # All fields commit the same accepted prefix. Only the available rows may differ.
        spans = self._copy_spans[-1, : len(slots)]
        spans["slot"], spans["decode_step"] = slots, decode_steps
        spans["row_count"] = np.minimum(accepted_rows, self._ring_size)
        spans["dest_row"] = state["window_end"][slots] - spans["row_count"]
        staging_offset = (
            self._ring_size + banks * self._verification_width + accepted_rows - spans["row_count"]
        )
        spans["source_row"] = slots * self._rows_per_slot + staging_offset
        available = staged["row_count"][slots, banks] >= accepted_rows[:, None]
        buffer_ids = staged["buffer_id"][slots, banks] if self._has_alternate_dtype else None
        return spans, available, buffer_ids

    def _readable_windows(self, requests, layer):
        """Select complete windows in caller order, grouping only incompatible native formats."""
        if self._subscriptions is None or (layout := self._layer_layouts.get(layer)) is None:
            return None
        self._update_coverage()
        columns, read_indices = layout
        order, live_requests, slots = self._request_slots(requests)
        if not len(slots):
            return None
        self._check_slot_owners(live_requests, slots)
        decode_steps = self._request_state["decode_step"][slots]
        bank = 0
        if self._overlap_flags is not None or self._verification_width:
            if self._read_previous_batch:
                decoding, bank = self._overlap_flags[slots].T
                decode_steps -= decoding
            finished = _request_column(live_requests, "is_finished", bool)
            if finished.any():
                if not self._read_previous_batch:
                    bank = np.zeros(len(slots), dtype=np.uint8)
                decode_steps[finished] = np.maximum(
                    0, _request_column(live_requests[finished], "py_decoding_iter") - 1
                )
                ahead = self._request_state["decode_step"][slots[finished]] > decode_steps[finished]
                bank[finished] = ahead & (self._verification_width == 0)
        fields = self._coverage[bank, slots, columns]
        written_steps, window_ends, contiguous_rows = fields.transpose(2, 0, 1)[:3]
        window_end = window_ends[:, 0]
        length = np.minimum(self.width, window_end)
        valid = (length > 0) & (length >= self._request_state["prompt_rows"][slots])
        valid &= np.all(
            (written_steps == decode_steps[:, None])
            & (window_ends == window_end[:, None])
            & (contiguous_rows >= length[:, None]),
            axis=1,
        )
        selected = valid.nonzero()[0]
        if not len(selected):
            return None
        if self._has_alternate_dtype:
            groups = []
            remaining = selected
            while len(remaining):
                ids = fields[remaining, :, 3]
                same = (ids == ids[0]).all(axis=1)
                buffers = tuple(map(self._buffers_by_id.__getitem__, ids[0]))
                count = np.count_nonzero(same)
                groups.append((buffers, count))
                if count == len(remaining):
                    break
                # Keep caller order within each group and upload the combined index once.
                matched = remaining[same]
                remaining[count:] = remaining[~same]
                remaining[:count] = matched
                remaining = remaining[count:]
        else:
            groups = [(self._buffers_by_id[columns], len(selected))]
        lengths = length[selected]
        starts = (window_end[selected] - lengths) % self._ring_size
        return groups, read_indices, (order[selected], slots[selected], starts, lengths)

    @contextmanager
    def read(
        self,
        requests: Sequence[LlmRequest] | LlmRequest,
        layer: int | None = None,
        *,
        field: str = "q",
    ) -> Iterator[tuple[QueryBatch, ...] | torch.Tensor | None]:
        """Read a batch of native windows or a single request's ordered field on the caller stream."""
        single = not isinstance(requests, Sequence)
        if single and requests.py_request_resources_released:
            raise RuntimeError("Query window does not belong to this request or prefill")
        windows = self._readable_windows((requests,) if single else requests, layer)
        if windows is None or (single and (layer is None or field not in self.fields)):
            yield None if single else ()
            return

        groups, table, indices = windows
        buffers, _ = groups[0]
        if single:
            buffers = (buffers[self.fields.index(field)],)
        with ExitStack() as stack:
            # All native layouts of a field share its last-use event.
            for buffer in buffers:
                key = buffer.key
                if key not in self._last_use_events:
                    raise RuntimeError("Query buffer already in use")
                event = self._last_use_events.pop(key)
                stack.callback(self._last_use_events.__setitem__, key, event)
                stack.enter_context(use_buffers(event))
            if single:
                _, slots, starts, lengths = indices
                yield buffers[0].window(slots[0], int(starts[0]), int(lengths[0]))
                return

            table = self._upload_row_indices(table, indices)
            batches = []
            offset = 0
            for views, count in groups:
                end = offset + count
                rows = {view.key: view.rings for view in views}
                batches.append(QueryBatch(rows, table if len(groups) == 1 else table[offset:end]))
                offset = end
            yield tuple(batches)

    # Request retirement and worker teardown

    def finish_request(self, request: LlmRequest, on_finish: Callable[[LlmRequest], None]) -> None:
        """Run the policy even if verification fails. Release its slot after the callback."""
        if self._subscriptions is None:
            on_finish(request)
            return
        try:
            try:
                self.commit_step(finishing=request)
            finally:
                on_finish(request)
        finally:
            slot = request.py_seq_slot
            if slot is not None and self._slot_owners[slot] is request:
                self._slot_owners[slot] = None
                self._slot_by_id.pop(request.py_request_id, None)
                self._context_ids.discard(request.py_request_id)
                self._copy_plans.clear()
                self._uploaded_plan = None, 0

    def close(self) -> None:
        """Detach this worker's subscriptions without losing the policy's capture settings."""
        self._sources = self._graph_writes = self._slot_owners = None
        self._local_phases = QueryPhase(0)
        self.requires_prompt_recomputation = False
        stack, self._subscriptions = self._subscriptions, None
        if stack is None:
            return
        try:
            stack.close()
        finally:
            # A failed graph replay may leave an index upload without a later Q write.
            for _, _, ready in self._index_staging:
                wait_event(ready)
            for event in self._last_use_events.values():
                if event is not None:
                    wait_event(event)
            self._request_state = self._coverage = self._copy_spans = None
            self._pending_verification = self._overlap_flags = None
            self._write_index = self._graph_index = None
            self._index_stream = self._index_last_use = None
            self._uploaded_plan = None, 0
            self._copy_plans.clear()
            self._index_staging.clear()
            self._layer_layouts.clear()
            self._buffers_by_dtype.clear()
            self._buffers_by_id.clear()
            self._last_use_events.clear()
            self._slot_by_id.clear()
            self._context_ids.clear()
            self._written_fields.clear()
            self._prompt_fields.clear()
