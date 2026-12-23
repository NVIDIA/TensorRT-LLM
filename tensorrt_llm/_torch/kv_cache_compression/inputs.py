# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture request-local Q after the decoder applies normalization and positional encoding."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._utils import prefer_pinned

from ..pyexecutor import device_copy
from ..pyexecutor.ced_replay import encoder_replay_tokens
from ..utils import get_model_extra_attrs
from .buffers import use_buffers
from .query_sources import QueryKey, QueryPhase, QuerySource, resolve_query_sources

if TYPE_CHECKING:
    from ..attention.backends.interface import AttentionMetadata
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.model_engine import ModelEngine
    from ..pyexecutor.scheduler import ScheduledRequests


class QueryReusePolicy(Enum):
    """Choose how a policy handles prompt rows that a cache hit can skip."""

    SKIP_IF_INCOMPLETE = auto()
    RECOMPUTE_WINDOW = auto()


@dataclass(frozen=True)
class QueryWindowSpec:
    """Select layers, phases and native fields for one request-local window.

    A policy can request companion fields such as block scales. All fields must cover
    the same tokens. The optional callback selects the end of a fixed prefill window.
    """

    layers: tuple[int, ...]
    width: int
    include_phase: QueryPhase = QueryPhase.CONTEXT
    end: Callable[[LlmRequest], int] | None = None
    fields: tuple[str, ...] = ("q",)
    on_reuse: QueryReusePolicy = QueryReusePolicy.SKIP_IF_INCOMPLETE

    def __post_init__(self) -> None:
        layers = set(self.layers)
        if self.width <= 0 or min(layers, default=-1) < 0 or len(layers) != len(self.layers):
            raise ValueError("Query capture needs a positive width and distinct layers")
        if (
            not self.fields
            or len(set(self.fields)) != len(self.fields)
            or not all(isinstance(name, str) and name for name in self.fields)
        ):
            raise ValueError("Query capture needs distinct nonempty field names")
        if not isinstance(self.include_phase, QueryPhase) or not self.include_phase:
            raise ValueError("Select at least one query phase")
        if (
            QueryPhase.CONTEXT_CHUNK in self.include_phase
            and QueryPhase.CONTEXT in self.include_phase
        ):
            raise ValueError("Choose either a prompt window or a window for each chunk")
        if self.include_phase != QueryPhase.CONTEXT and self.end is not None:
            raise ValueError("A rolling query window cannot have a fixed prefill boundary")
        if not isinstance(self.on_reuse, QueryReusePolicy):
            raise ValueError("Select a query reuse policy")
        if self.requires_recompute and self.include_phase == QueryPhase.GENERATION:
            raise ValueError("Recomputing a prompt window requires context capture")

    @property
    def requires_recompute(self) -> bool:
        return self.on_reuse == QueryReusePolicy.RECOMPUTE_WINDOW

    def prompt_end(self, request: LlmRequest) -> int:
        end = self.end(request) if self.end is not None else request.prompt_len
        if not isinstance(end, int) or not 0 < end <= request.prompt_len:
            raise ValueError("Query window end must be inside the current prefill")
        return end

    def recompute_tail(self, request: LlmRequest) -> int:
        """Request all rows from the start of the window through the end of the prompt."""
        return request.prompt_len - max(0, self.prompt_end(request) - self.width)


class _Rows(NamedTuple):
    """Logical end and contiguous coverage in the request's local ring."""

    data: torch.Tensor | None
    end: int
    valid: int
    generation: int


class _QueryBuffer:
    """View one allocation by request slot or by destination row."""

    def __init__(self, rows: torch.Tensor, size: int) -> None:
        self.slots = rows[:, :size].unbind(0)
        self.stride = rows.size(1)
        self.flat = rows.flatten(0, 1)

    def scatter(self, snapshot: torch.Tensor, indices: list[int]) -> None:
        dst_rows = device_copy.upload(
            device_copy.CopySite.KVCC_QUERY_ROWS,
            indices,
            dtype=torch.long,
            device=snapshot.device,
        )
        dst, src = self.flat, snapshot[: len(indices)]
        if src.element_size() == 1:
            # CUDA index_copy_ lacks some one-byte dtypes. Copy their bits unchanged.
            dst, src = dst.view(torch.uint8), src.view(torch.uint8)
        dst.index_copy_(0, dst_rows, src)


@dataclass
class _RequestWindow:
    request: LlmRequest
    prompt_len: int
    slot: int
    end: int
    written: dict[QueryKey, _Rows] = field(default_factory=dict)
    chunks: int = 0
    generation: int = 0
    selected: bool = True
    confirmed: int = 0
    pending: dict[int, dict[QueryKey, tuple[_QueryBuffer | None, int, int]]] = field(
        default_factory=dict
    )


class _CopyPlan(NamedTuple):
    """A destination of None identifies the target rows of one generation step."""

    request_ids: list[int]
    prompt_lens: list[int]
    num_contexts: int
    num_tokens: int
    spans: list[tuple[_RequestWindow, int, int | None, int]]
    packed_decode: bool = False


class QueryWindows:
    """Keep native queries in the slots that KVCC receives from the executor."""

    def __init__(
        self,
        spec: QueryWindowSpec,
        capacity: int,
        sources: dict[QueryKey, QuerySource],
        *,
        graph=None,
        overlap=False,
        verify_width: int = 0,
        device="cuda",
    ) -> None:
        self.spec, self.capacity = spec, capacity
        self.layers = frozenset(layer for layer, _ in sources)
        self._per_chunk = QueryPhase.CONTEXT_CHUNK in spec.include_phase
        self._context = self._per_chunk or QueryPhase.CONTEXT in spec.include_phase
        self._generation = QueryPhase.GENERATION in spec.include_phase
        # Verification rows wait outside the ring until sampling commits the step.
        self._overlap = overlap and self._generation
        self._verify_width = verify_width if self._generation else 0
        self._size = spec.width + int(self._overlap and not self._verify_width)
        slot_rows = self._size + self._verify_width * (1 + int(self._overlap))
        self._owners: dict[int, _RequestWindow] = {}
        self._contexts: dict[int, LlmRequest] = {}
        self._generations: dict[int, LlmRequest] = {}
        self._plan: _CopyPlan | None = None
        self._batch_id = 0
        self._read_previous = False
        self._previous: dict[tuple[int, QueryKey], _Rows | None] = {}
        self._storage: dict[tuple[QueryKey, torch.dtype], _QueryBuffer] = {}
        self._events: dict[QueryKey, torch.cuda.Event | None] = {}
        self._snapshots: dict[tuple[QueryKey, torch.dtype], torch.Tensor] = {}
        self._ready: dict[QueryKey, torch.cuda.Event] = {}
        self._scatter_stream: torch.cuda.Stream | None = None
        self._ordered: dict[tuple[QueryKey, torch.dtype], torch.Tensor] = {}
        self._captured: dict[int, tuple[weakref.ReferenceType, dict[QueryKey, torch.Tensor]]] = {}

        pinned = torch.device(device).type == "cpu" and prefer_pinned()
        with ExitStack() as stack:
            for key, source in sources.items():
                heads, dim, dtype = source.geometry
                rows = torch.empty(
                    (capacity, slot_rows, heads, dim),
                    dtype=dtype,
                    device=device,
                    pin_memory=pinned,
                )
                self._storage[key, dtype] = _QueryBuffer(rows, self._size)
                if (alt := source.alternate_dtype) is not None:
                    # With overlap the previous format can still be in use.
                    if self._overlap or self._verify_width or alt.itemsize > dtype.itemsize:
                        alternate = torch.empty_like(rows, dtype=alt)
                    else:
                        alternate = rows.view(alt).view(capacity, -1, heads, dim)
                    self._storage[key, alt] = _QueryBuffer(alternate, self._size)
                self._events[key] = (
                    torch.cuda.current_stream(rows.device).record_event() if rows.is_cuda else None
                )
                source.subscribe(stack, partial(self.record, key[0], field=key[1]))
            for key, buffer in self._storage.items():
                slots = buffer.slots
                if self._generation and spec.width > 1:
                    self._ordered[key] = torch.empty_like(slots[0][: spec.width])
                if graph is not None and QueryPhase.GENERATION in sources[key[0]].phases:
                    self._snapshots[key] = slots[0].new_empty(
                        (capacity * (self._verify_width or 1), *slots[0].shape[1:])
                    )
            if self._snapshots:
                if self._generation:
                    self._scatter_stream = torch.cuda.Stream(device=device)
                    self._ready = {i: torch.cuda.Event(external=True) for i in self._events}
                graph.register_post_replay_hook(self._after_replay)
                stack.callback(graph.unregister_post_replay_hook, self._after_replay)
            self._subscriptions = stack.pop_all()

    @classmethod
    def bind(
        cls,
        spec: QueryWindowSpec,
        model_engine: ModelEngine,
        *,
        capacity: int,
        role: str | None = None,
    ) -> QueryWindows | None:
        """Subscribe once at startup. Do not change graph, compilation or fusion settings."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        if role is not None:
            local = QueryPhase[role.upper()]
            if local == QueryPhase.CONTEXT:
                local |= QueryPhase.CONTEXT_CHUNK
            if not (phases := spec.include_phase & local):
                return None
            spec = replace(
                spec,
                include_phase=phases,
                on_reuse=QueryReusePolicy.SKIP_IF_INCOMPLETE
                if role == "generation"
                else spec.on_reuse,
            )
        args, mapping = model_engine.llm_args, model_engine.mapping
        if (
            mapping.cp_size != 1
            or getattr(mapping, "helix_repurposed_cp_size", 1) > 1
            or args.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
            or args.torch_compile_config is not None
        ):
            return None
        if QueryPhase.GENERATION in spec.include_phase and getattr(args, "max_beam_width", 1) != 1:
            return None
        verify_width = 0
        decoding = model_engine.spec_config
        if decoding is not None and QueryPhase.GENERATION in spec.include_phase:
            mode = decoding.spec_dec_mode
            if not (
                decoding.is_linear_tree
                and not getattr(decoding, "use_dynamic_tree", False)
                and (
                    mode.is_mtp_one_model()
                    or mode.is_eagle3_one_model()
                    or mode.is_draft_target_one_model()
                )
            ):
                return None
            verify_width = decoding.tokens_per_gen_step
        available = resolve_query_sources(model_engine.model, spec.layers, spec.fields)
        # Subscribe to complete local layers only. Never publish packed data without its scales.
        # Chunk selection uses the same attention producer as a fixed prompt window.
        required = spec.include_phase
        if QueryPhase.CONTEXT_CHUNK in required:
            required = (required & QueryPhase.GENERATION) | QueryPhase.CONTEXT
        sources = {}
        for layer in spec.layers:
            keys = [(layer, name) for name in spec.fields]
            if all(k in available and required in available[k].phases for k in keys):
                sources.update((k, available[k]) for k in keys)
        if not sources:
            return None
        graph = getattr(model_engine, "cuda_graph_runner", None)
        return cls(
            spec,
            capacity,
            sources,
            graph=graph if getattr(graph, "enabled", False) else None,
            overlap=not getattr(args, "disable_overlap_scheduler", True) or mapping.pp_size > 1,
            verify_width=verify_width,
        )

    def start_request(self, req: LlmRequest) -> None:
        slot = req.py_seq_slot
        if slot is None or not 0 <= slot < self.capacity:
            raise ValueError("Invalid query capture slot")
        end = self.spec.prompt_end(req) if self._context else 0
        self._owners[slot] = _RequestWindow(req, req.prompt_len, slot, end)

    def prepare_batch(
        self,
        scheduled_batch: ScheduledRequests,
        should_capture: Callable[[LlmRequest, QueryPhase, int], bool] | None = None,
    ) -> None:
        """Select once per request before the forward. All layers share the selection."""
        self._plan = None
        self._batch_id = id(scheduled_batch)
        self._read_previous = False
        self._previous.clear()
        self._contexts = {r.py_request_id: r for r in scheduled_batch.context_requests}
        if self._per_chunk or (self._context and should_capture is not None):
            for req in self._contexts.values():
                if req.is_dummy:
                    continue
                window = self._owner(req)
                if self._per_chunk:
                    window.written.clear()
                    window.end = 0
                    window.chunks += 1
                    window.selected = should_capture is None or should_capture(
                        req, QueryPhase.CONTEXT_CHUNK, window.chunks
                    )
                elif req.is_first_context_chunk and not should_capture(req, QueryPhase.CONTEXT, 1):
                    window.end = 0

        if self._generation:
            self._generations = {r.py_request_id: r for r in scheduled_batch.generation_requests}
            for req in self._generations.values():
                if req.is_dummy:
                    continue
                # A generation worker receives KV but no prefill queries.
                if req.py_seq_slot not in self._owners:
                    self.start_request(req)
                window = self._owner(req)
                window.generation += 1
                window.selected = should_capture is None or should_capture(
                    req, QueryPhase.GENERATION, window.generation
                )

    def select_batch(self, scheduled_batch: ScheduledRequests) -> None:
        """Select the batch that KVCC will pass to the step-end hooks."""
        self._read_previous = self._overlap and id(scheduled_batch) != self._batch_id
        if self._verify_width:
            for req in scheduled_batch.generation_requests:
                window = self._owners.get(req.py_seq_slot)
                if window is not None and window.request is req:
                    self._confirm(window)

    def _confirm(self, window: _RequestWindow) -> None:
        """Commit only the target inputs that produced tokens the sampler appended."""
        req = window.request
        step = req.py_decoding_iter - 1  # Prefill produced the first output.
        total = req.max_beam_num_tokens - window.prompt_len - 1
        count = total - window.confirmed
        if count <= 0:
            return
        window.confirmed = total
        for key, (buffer, src, offered) in window.pending.pop(step, {}).items():
            old = window.written.get(key)
            start = max(old.end if old else 0, min(window.end, self.spec.width))
            end = start + count
            if buffer is None or count > offered:
                window.written[key] = _Rows(None, end, 0, step)
                continue
            rows = buffer.slots[window.slot]
            valid = old.valid if old and old.end == start and old.data is rows else 0
            # One verification can produce more rows than the whole window.
            keep = min(count, self._size)
            dst = (end - keep) % self._size
            first = min(keep, self._size - dst)
            src += count - keep
            with use_buffers(self._events[key]) as stream:
                copy = device_copy.row_copier(
                    device_copy.CopySite.KVCC_QUERY, rows, buffer.flat, stream
                )
                if (
                    copy is None
                    or not copy(src, dst, first)
                    or (first < keep and not copy(src + first, 0, keep - first))
                ):
                    raise RuntimeError("Invalid verification query layout")
            window.written[key] = _Rows(rows, end, valid + count, step)

    def release(self, request: LlmRequest) -> None:
        for batch in (self._contexts, self._generations):
            if batch.get(request.py_request_id) is request:
                del batch[request.py_request_id]
                self._plan = None
        window = self._owners.get(request.py_seq_slot)
        if window is not None and window.request is request:
            del self._owners[window.slot]

    def close(self) -> None:
        self._subscriptions.close()
        for event in self._events.values():
            if event is not None:
                event.synchronize()
        self._plan = None
        self._owners.clear()
        self._contexts.clear()
        self._generations.clear()
        self._events.clear()
        self._previous.clear()
        self._storage.clear()
        self._ready.clear()
        self._snapshots.clear()
        self._ordered.clear()
        self._captured.clear()

    def _owner(self, request: LlmRequest) -> _RequestWindow:
        window = self._owners.get(request.py_seq_slot)
        if (
            window is None
            or window.request is not request
            or window.prompt_len != request.prompt_len
        ):
            raise RuntimeError("Query window does not belong to this request or prefill")
        return window

    def _plan_copies(self, md: AttentionMetadata) -> _CopyPlan | None:
        """Use the decoder's packed order and the scheduler's request phases."""
        ids, lengths, n = md.request_ids, md.prompt_lens or [], md.num_contexts
        if not ids or len(ids) < n or len(lengths) < n or len(set(ids[:n])) != n:
            return None
        if n != len(self._contexts) and not self._contexts.keys() <= set(ids):
            return None
        # Attention metadata keeps the executed row lengths on the host, including padding.
        verify = None
        if self._verify_width and n < len(ids):
            if md.seq_lens is None or md.seq_lens.is_cuda or len(md.seq_lens) < len(ids):
                return None
            verify = md.seq_lens.tolist()
        spans = []
        offset = 0
        for i, rid in enumerate(ids):
            count = lengths[i] if i < n else (verify[i] if verify else 1)
            src, offset = offset, offset + count  # Dummy rows take space too.
            req = self._contexts.get(rid)
            if req is None:
                if i < n:
                    return None
                req = self._generations.get(rid)
                if req is not None and not req.is_dummy:
                    window = self._owner(req)
                    if window.selected:
                        if not 0 < count <= (self._verify_width or 1):
                            raise ValueError("Invalid target verification width")
                        spans.append((window, src, None, count))
                continue
            if encoder_replay_tokens(req):
                # Some layers drop replay rows. No shared offsets are safe.
                return _CopyPlan(ids.copy(), lengths.copy(), n, 0, [])
            if req.is_dummy or not self._context:
                continue
            if count != req.context_chunk_size:
                raise ValueError("Query plan does not match packed context rows")
            window = self._owner(req)
            begin = req.context_current_position
            if not 0 <= begin <= begin + count <= window.prompt_len:
                raise ValueError("Context rows outside the query window's prompt")
            if self._per_chunk:
                if window.selected:
                    # The executor can trim this chunk after KVCC prepares the batch.
                    window.end = min(count, self.spec.width)
                    spans.append((window, src + count - window.end, 0, window.end))
                continue
            first = max(0, window.end - self.spec.width)
            left, right = max(begin, first), min(begin + count, window.end)
            if right > left:
                spans.append((window, src + left - begin, left - first, right - left))
        # Use a single scatter for the live prefix of a decode snapshot. Keep direct
        # copies for one request, promoted context tokens and gaps in the packed batch.
        packed_decode = (
            md.is_cuda_graph
            and not self._verify_width
            and len(spans) > 1
            and all(src == i and dst is None for i, (_, src, dst, _) in enumerate(spans))
        )
        # A producer can emit context rows alone even in a mixed batch.
        return _CopyPlan(ids.copy(), lengths.copy(), n, sum(lengths[:n]), spans, packed_decode)

    def record(self, layer: int, query: torch.Tensor | None, *, field: str = "q") -> None:
        """Receive the native producer's Q, or None if this path did not materialize Q."""
        key = (layer, field)
        ref = (get_model_extra_attrs() or {}).get("attention_metadata")
        md = ref() if ref else None
        if md is None:
            return
        if md.is_cuda_graph:
            # Warmup uses graph metadata too. Only actual capture installs a replay copy.
            if not self._snapshots or not torch.cuda.is_current_stream_capturing():
                return
            entry = self._captured.get(id(md))
            if entry is None or entry[0]() is not md:
                entry = self._captured[id(md)] = (weakref.ref(md), {})
            entry[1].pop(key, None)
            snapshot = self._snapshots.get((key, query.dtype)) if query is not None else None
            if (
                snapshot is not None
                and 0 < md.num_generations <= self.capacity
                and not md.num_contexts
            ):
                copy = device_copy.row_copier(
                    device_copy.CopySite.KVCC_QUERY,
                    snapshot,
                    query,
                    torch.cuda.current_stream(snapshot.device),
                )
                count = len(query) if self._verify_width else md.num_generations
                if 0 < count <= len(snapshot) and copy is not None and copy(0, 0, count):
                    # Other graph sizes share this storage. Only these rows belong to this replay.
                    entry[1][key] = snapshot[:count]
                    # Signal from inside the graph as soon as this field is stable.
                    if self._scatter_stream is not None:
                        self._ready[key].record()
            return
        if query is not None and query.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        self._record_rows(key, query, md)

    def _after_replay(self, graph_key, num_tokens, static_tensors, current_inputs):
        if not self._contexts and not self._generations:
            return
        md = current_inputs["attn_metadata"]
        entry = self._captured.get(id(md))
        written = entry[1] if entry and entry[0]() is md else {}
        # Join through use_buffers before the next replay can overwrite a snapshot.
        stream = self._scatter_stream
        consumer = torch.cuda.current_stream() if stream is not None else None
        with torch.cuda.stream(stream):
            for key in self._events:
                if stream is not None and key in written:
                    stream.wait_event(self._ready[key])
                self._record_rows(key, written.get(key), md, consumer=consumer)

    def _record_rows(self, key, query, md, *, consumer=None):
        if not self._contexts and not self._generations:
            return
        plan = self._plan
        if (
            plan is None
            or plan.request_ids != md.request_ids
            or plan.prompt_lens != (md.prompt_lens or [])
            or plan.num_contexts != md.num_contexts
        ):
            plan = self._plan = self._plan_copies(md)
        if plan is None or not plan.spans:
            return
        if key not in self._events:
            raise RuntimeError("Query buffer already in use")
        buffer = self._storage.get((key, query.dtype)) if query is not None else None
        if buffer is not None and (query.ndim not in (2, 3) or len(query) < plan.num_tokens):
            buffer = None
        indices: list[int] = []
        with use_buffers(self._events[key], consumer=consumer) as stream:
            copy = None
            if buffer is not None and not plan.packed_decode:
                copy = device_copy.row_copier(
                    device_copy.CopySite.KVCC_QUERY, buffer.flat, query, stream
                )
            for window, src, dst, count in plan.spans:
                if dst is None and self._verify_width:
                    # Overlap can start the next verification before this one commits.
                    step = window.generation
                    offset = (step % 2 if self._overlap else 0) * self._verify_width
                    target = window.slot * buffer.stride + self._size + offset if buffer else 0
                    staged = buffer if copy is not None and copy(src, target, count) else None
                    window.pending.setdefault(step, {})[key] = (staged, target, count)
                    continue
                old = window.written.get(key)
                rows = buffer.slots[window.slot] if buffer is not None else None
                if self._overlap:
                    self._previous.setdefault((window.slot, key), old)
                if dst is None:
                    dst = max(old.end if old else 0, min(window.end, self.spec.width))
                elif old and old.data is not None:
                    if dst < old.end or (not self._generation and old.data is not rows):
                        continue  # Only one format can complete a fixed prefill window.
                valid = old.valid if old and old.end == dst and old.data is rows else 0
                if buffer is not None:
                    target = window.slot * buffer.stride + dst % self._size
                    if plan.packed_decode:
                        indices.append(target)
                    elif copy is None or not copy(src, target, count):
                        rows = None
                if rows is None:
                    window.written[key] = _Rows(None, dst + count, 0, window.generation)
                    continue
                window.written[key] = _Rows(rows, dst + count, valid + count, window.generation)
            if indices and buffer is not None:
                buffer.scatter(query, indices)

    def _complete_rows(self, window: _RequestWindow, key: QueryKey) -> _Rows | None:
        state = window.written.get(key)
        generation = window.generation
        if (self._overlap or self._verify_width) and window.request.is_finished:
            # The response can complete with one extra forward in flight.
            generation = max(0, window.request.py_decoding_iter - 1)
            if state is not None and state.generation != generation:
                state = self._previous.get((window.slot, key))
        elif self._read_previous:
            state = self._previous.get((window.slot, key), state)
            if window.request.py_request_id in self._generations:
                generation -= 1
        if (
            state is None
            or state.generation != generation
            or state.data is None
            or state.valid < min(self.spec.width, max(window.end, state.end))
        ):
            return None
        return state

    @contextmanager
    def query_window(
        self, request: LlmRequest, layer: int, *, field: str = "q"
    ) -> Iterator[torch.Tensor | None]:
        """Borrow one native field in chronological order as [tokens, local heads, stored elements]."""
        key = (layer, field)
        window = self._owner(request)
        if self._verify_width and request.is_finished:
            # A final response can release the slot before the step-end hook.
            self._confirm(window)
        state = self._complete_rows(window, key)
        if state is None or state.data is None:
            yield None
            return
        for name in self.spec.fields:
            if name != field:
                other = self._complete_rows(window, (layer, name))
                if other is None or other.end != state.end:
                    yield None
                    return
        width = self.spec.width
        if key not in self._events:
            raise RuntimeError("Query buffer already in use")
        event = self._events.pop(key)
        try:
            with use_buffers(event) as stream:
                rows, end = state.data, state.end
                length = min(width, end)
                start = (end - length) % self._size
                if start + length <= self._size:
                    yield rows if length == self._size else rows[start : start + length]
                    return
                ordered = self._ordered[key, rows.dtype]
                tail = self._size - start
                copy = device_copy.row_copier(
                    device_copy.CopySite.KVCC_QUERY, ordered, rows, stream
                )
                if copy is None or not copy(start, 0, tail) or not copy(0, tail, length - tail):
                    raise RuntimeError("Invalid query ring layout")
                yield ordered
        finally:
            self._events[key] = event
