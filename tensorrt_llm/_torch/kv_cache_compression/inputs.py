# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture request-local Q after the decoder applies normalization and positional encoding."""

from __future__ import annotations

import weakref
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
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


_CONTEXT_MODES = QueryPhase.CONTEXT | QueryPhase.CONTEXT_CHUNK


class QueryReusePolicy(Enum):
    """Choose how a policy handles prompt rows that a cache hit can skip."""

    SKIP_IF_INCOMPLETE = auto()
    RECOMPUTE_WINDOW = auto()


@dataclass(frozen=True)
class QueryWindowSpec:
    """Select native fields and either a fixed prompt tail or a rolling window."""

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
        phase = self.include_phase
        if not isinstance(phase, QueryPhase) or not phase:
            raise ValueError("Select at least one query phase")
        if _CONTEXT_MODES in phase:
            raise ValueError("Choose either a prompt window or a window for each chunk")
        if phase != QueryPhase.CONTEXT and self.end is not None:
            raise ValueError("A rolling query window cannot have a fixed prefill boundary")
        if not isinstance(self.on_reuse, QueryReusePolicy):
            raise ValueError("Select a query reuse policy")
        if self.requires_recompute and phase == QueryPhase.GENERATION:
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

    buffer: _QueryBuffer | None
    end: int
    valid: int
    generation: int


class _QueryBuffer:
    """View one allocation by request slot or by destination row."""

    def __init__(self, rows, size, width, snapshot_rows) -> None:
        self.slots = rows[:, :size].unbind(0)
        self.stride = rows.size(1)
        self.flat = rows.flatten(0, 1)
        self.ordered = torch.empty_like(self.slots[0][:width]) if width > 1 else None
        self.snapshot = rows.new_empty((snapshot_rows, *rows.shape[2:])) if snapshot_rows else None


@dataclass(slots=True)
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

    layout: tuple[list[int], list[int], int]
    context_rows: int
    spans: list[tuple[_RequestWindow, int, int | None, int]]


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
        self._per_chunk = QueryPhase.CONTEXT_CHUNK in spec.include_phase
        self._context = bool(_CONTEXT_MODES & spec.include_phase)
        self._generation = QueryPhase.GENERATION in spec.include_phase
        # Verification rows wait outside the ring until sampling commits the step.
        self._overlap = overlap and self._generation
        self._verify_width = verify_width if self._generation else 0
        self._size = spec.width + int(self._overlap and not self._verify_width)
        slot_rows = self._size + self._verify_width * (1 + int(self._overlap))
        self._owners: dict[int, _RequestWindow] = {}
        self._contexts: dict[int, LlmRequest] = {}
        self._generations: dict[int, _RequestWindow] = {}
        self._plan: _CopyPlan | None = None
        self._batch_id = 0
        self._read_previous = False
        self._previous: dict[tuple[int, QueryKey], _Rows | None] = {}
        self._storage: dict[tuple[QueryKey, torch.dtype], _QueryBuffer] = {}
        self._events: dict[QueryKey, torch.cuda.Event | None] = {}
        self._ready: dict[QueryKey, torch.cuda.Event] = {}
        self._replay_stream: torch.cuda.Stream | None = None
        self._captured: dict[int, tuple[weakref.ReferenceType, dict[QueryKey, torch.Tensor]]] = {}

        device = torch.device(device)
        pinned = device.type == "cpu" and prefer_pinned()
        if device.type == "cuda":
            device_copy.warmup_row_copies(capacity)
        width = spec.width if self._generation else 0
        with ExitStack() as stack:
            for key, source in sources.items():
                heads, dim, dtype = source.geometry
                shape = (capacity, slot_rows, heads, dim)
                rows = torch.empty(shape, dtype=dtype, device=device, pin_memory=pinned)
                # A decode graph can also execute the last prompt token.
                replay = graph is not None and QueryPhase.GENERATION in source.phases
                snapshot_rows = capacity * (self._verify_width or 1) if replay else 0
                self._storage[key, dtype] = _QueryBuffer(rows, self._size, width, snapshot_rows)
                if (alt := source.alternate_dtype) is not None:
                    if self._overlap or self._verify_width or alt.itemsize > dtype.itemsize:
                        rows = torch.empty_like(rows, dtype=alt)
                    else:
                        rows = rows.view(alt).view(capacity, -1, heads, dim)
                    self._storage[key, alt] = _QueryBuffer(rows, self._size, width, snapshot_rows)
                self._events[key] = (
                    torch.cuda.current_stream(device).record_event() if rows.is_cuda else None
                )
                if replay and self._generation:
                    self._ready[key] = torch.cuda.Event(external=True)
                source.subscribe(stack, partial(self.record, key[0], field=key[1]))
            if self._ready:
                self._replay_stream = torch.cuda.Stream(device=device)
            if graph is not None and any(b.snapshot is not None for b in self._storage.values()):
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

        phases = spec.include_phase
        if role is not None:
            local = _CONTEXT_MODES if role == "context" else QueryPhase[role.upper()]
            phases &= local
            if not phases:
                return None
            reuse = spec.on_reuse if role == "context" else QueryReusePolicy.SKIP_IF_INCOMPLETE
            spec = replace(spec, include_phase=phases, on_reuse=reuse)
        args, mapping = model_engine.llm_args, model_engine.mapping
        if (
            mapping.cp_size != 1
            or getattr(mapping, "helix_repurposed_cp_size", 1) > 1
            or args.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
            or args.torch_compile_config is not None
        ):
            return None
        verify_width = 0
        if QueryPhase.GENERATION in phases:
            if getattr(args, "max_beam_width", 1) != 1:
                return None
            if (decoding := model_engine.spec_config) is not None:
                mode = decoding.spec_dec_mode
                if not decoding.is_linear_tree or getattr(decoding, "use_dynamic_tree", False):
                    return None
                if not (
                    mode.is_mtp_one_model()
                    or mode.is_eagle3_one_model()
                    or mode.is_draft_target_one_model()
                ):
                    return None
                verify_width = decoding.tokens_per_gen_step
        available = resolve_query_sources(model_engine.model, spec.layers, spec.fields)
        # Both prefill modes read the same producer. Packed queries require all their fields.
        required = phases
        if QueryPhase.CONTEXT_CHUNK in phases:
            required = (phases & QueryPhase.GENERATION) | QueryPhase.CONTEXT
        sources = {}
        for layer in spec.layers:
            keys = [(layer, name) for name in spec.fields]
            if all(k in available and required in available[k].phases for k in keys):
                sources.update((k, available[k]) for k in keys)
            elif spec.requires_recompute:
                raise ValueError("Cannot recompute a query window without a local source")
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

    def start_request(self, req: LlmRequest) -> _RequestWindow:
        slot = req.py_seq_slot
        if slot is None or not 0 <= slot < self.capacity:
            raise ValueError("Invalid query capture slot")
        end = self.spec.prompt_end(req) if self._context else 0
        window = self._owners[slot] = _RequestWindow(req, req.prompt_len, slot, end)
        return window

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

        if not self._generation:
            return
        self._generations.clear()
        for req in scheduled_batch.generation_requests:
            if req.is_dummy:
                continue
            # A generation worker receives KV but no prefill queries.
            window = self._owner(req, create=True)
            self._generations[req.py_request_id] = window
            window.generation += 1
            window.selected = should_capture is None or should_capture(
                req, QueryPhase.GENERATION, window.generation
            )

    def select_batch(self, scheduled_batch: ScheduledRequests) -> None:
        """Select the batch that KVCC will pass to the step-end hooks."""
        self._read_previous = self._overlap and id(scheduled_batch) != self._batch_id
        if self._verify_width:
            self._confirm(scheduled_batch.generation_requests)

    def _confirm(self, requests: Iterable[LlmRequest]) -> None:
        """Group confirmed target rows by field. A stop can shorten the accepted prefix."""
        writes = defaultdict(list)
        for req in requests:
            window = self._owners.get(req.py_seq_slot)
            if window is None or window.request is not req:
                continue
            # Prefill produced the first output. Count only the tokens the sampler appended.
            total = req.max_beam_num_tokens - window.prompt_len - 1
            count = total - window.confirmed
            if count <= 0:
                continue
            window.confirmed = total
            pending = window.pending.pop(req.py_decoding_iter - 1, {})
            for key, (buffer, src, offered) in pending.items():
                writes[key, buffer if count <= offered else None].append((window, src, None, count))
        for (key, buffer), spans in writes.items():
            self._write(key, buffer.flat if buffer else None, spans, confirmed=True)

    def release(self, request: LlmRequest) -> None:
        window = self._owners.get(request.py_seq_slot)
        if window is not None and window.request is request:
            del self._owners[window.slot]
            self._contexts.pop(request.py_request_id, None)
            self._generations.pop(request.py_request_id, None)
            self._plan = None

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
        self._captured.clear()

    def _owner(self, request: LlmRequest, *, create: bool = False) -> _RequestWindow:
        window = self._owners.get(request.py_seq_slot)
        if window is None and create:
            return self.start_request(request)
        if not window or window.request is not request or window.prompt_len != request.prompt_len:
            raise RuntimeError("Query window does not belong to this request or prefill")
        return window

    def _plan_copies(self, md: AttentionMetadata) -> _CopyPlan | None:
        """Use the decoder's packed order and the scheduler's request phases."""
        ids, lengths, n = md.request_ids, md.prompt_lens or [], md.num_contexts
        if not ids or (n and (len(lengths) < n or len(set(ids[:n])) != n)):
            return None
        if n != len(self._contexts) and not self._contexts.keys() <= set(ids):
            return None
        # Attention metadata keeps the executed row lengths on the host, including padding.
        verify = None
        if self._verify_width and n < len(ids):
            if md.seq_lens is None or md.seq_lens.is_cuda or len(md.seq_lens) < len(ids):
                return None
            verify = md.seq_lens.tolist()
        # Only eager forwards reuse the plan across independent producer calls.
        layout = (ids, lengths, n) if md.is_cuda_graph else (ids.copy(), lengths.copy(), n)
        spans = []
        offset = 0
        for i, rid in enumerate(ids):
            count = lengths[i] if i < n else (verify[i] if verify else 1)
            src, offset = offset, offset + count  # Dummy rows take space too.
            req = self._contexts.get(rid)
            if req is None:
                if i < n:
                    return None
                window = self._generations.get(rid)
                if window is not None and window.selected:
                    if verify and not 0 < count <= self._verify_width:
                        raise ValueError("Invalid target verification width")
                    spans.append((window, src, None, count))
                continue
            if encoder_replay_tokens(req):
                # Some layers drop replay rows. No shared offsets are safe.
                return _CopyPlan(layout, 0, [])
            if req.is_dummy or not self._context:
                continue
            if count != req.context_chunk_size:
                raise ValueError("Query plan does not match packed context rows")
            window = self._owner(req)
            begin = req.context_current_position
            if not 0 <= begin <= begin + count <= window.prompt_len:
                raise ValueError("Context rows outside the query window's prompt")
            if self._per_chunk:
                # The executor can trim this chunk after KVCC prepares the batch.
                if not window.selected:
                    continue
                window.end = min(count, self.spec.width)
                spans.append((window, src + count - window.end, 0, window.end))
            else:
                first = max(0, window.end - self.spec.width)
                left, right = max(begin, first), min(begin + count, window.end)
                if right > left:
                    spans.append((window, src + left - begin, left - first, right - left))
        return _CopyPlan(layout, sum(lengths[:n]), spans)

    def record(self, layer: int, query: torch.Tensor | None, *, field: str = "q") -> None:
        """Receive the native producer's Q, or None if this path did not materialize Q."""
        key = (layer, field)
        ref = (get_model_extra_attrs() or {}).get("attention_metadata")
        md = ref() if ref else None
        if md is None:
            return
        if not md.is_cuda_graph:
            if not self._contexts and not self._generations:
                return
            if query is not None and query.is_cuda and torch.cuda.is_current_stream_capturing():
                return
            plan = self._plan
            layout = (md.request_ids, md.prompt_lens or [], md.num_contexts)
            if plan is None or plan.layout != layout:
                plan = self._plan = self._plan_copies(md)
            if plan and plan.spans:
                # A producer may publish only the context prefix in a mixed batch.
                if query is not None and (query.ndim < 2 or len(query) < plan.context_rows):
                    query = None
                self._write(key, query, plan.spans)
            return
        if not torch.cuda.is_current_stream_capturing():
            return  # Graph warmup.
        entry = self._captured.get(id(md))
        if entry is None or entry[0]() is not md:
            entry = self._captured[id(md)] = (weakref.ref(md), {})
        written = entry[1]
        written.pop(key, None)
        buffer = self._storage.get((key, query.dtype)) if query is not None else None
        if buffer is None or buffer.snapshot is None or md.num_contexts or not md.num_generations:
            return
        snapshot = buffer.snapshot
        count = len(query) if self._verify_width else md.num_generations
        if not 0 < count <= len(snapshot):
            return
        stream = torch.cuda.current_stream(snapshot.device)
        copy = device_copy.row_copier(device_copy.CopySite.KVCC_QUERY, snapshot, query, stream)
        if copy is not None and copy(0, 0, count):
            # Graph sizes share storage. Expose only the rows written by this replay.
            written[key] = snapshot[:count]
            if self._replay_stream is not None:
                self._ready[key].record(stream)

    def _after_replay(self, graph_key, num_tokens, static_tensors, current_inputs):
        if not self._contexts and not self._generations:
            return
        md = current_inputs["attn_metadata"]
        plan = self._plan_copies(md)
        if not plan or not plan.spans:
            return
        entry = self._captured.get(id(md))
        written = entry[1] if entry and entry[0]() is md else {}
        # Decode rows have unit stride, so the last source identifies an unbroken prefix.
        spans = plan.spans
        dense = not self._contexts and not self._verify_width and spans[-1][1] + 1 == len(spans)
        indices = {} if dense and len(spans) > 1 else None
        # Join through use_buffers before the next replay can overwrite a snapshot.
        stream = self._replay_stream
        consumer = torch.cuda.current_stream() if stream is not None else None
        with torch.cuda.stream(stream):
            for key in self._events:
                query = written.get(key)
                if stream is not None and query is not None:
                    stream.wait_event(self._ready[key])
                self._write(key, query, spans, consumer=consumer, indices=indices)

    def _write(self, key, query, spans, *, consumer=None, confirmed=False, indices=None):
        """Write all spans of one field with one stream handoff and one layout check."""
        buffer = self._storage.get((key, query.dtype)) if query is not None else None
        stage = self._verify_width and not confirmed
        if key not in self._events:
            raise RuntimeError("Query buffer already in use")
        targets = (
            [] if indices is not None and buffer is not None and len(query) >= len(spans) else None
        )
        dst_rows = buffer.flat if buffer is not None and targets is None else None
        with (
            use_buffers(self._events[key], consumer=consumer) as stream,
            device_copy.row_copies(
                device_copy.CopySite.KVCC_QUERY, dst_rows, query, stream, len(spans)
            ) as copy,
        ):
            for window, src, dst, count in spans:
                step = window.request.py_decoding_iter - 1 if confirmed else window.generation
                base = window.slot * buffer.stride if buffer is not None else 0
                if stage and dst is None:
                    # Overlap can start the next verification before this one commits.
                    offset = (step % 2 if self._overlap else 0) * self._verify_width
                    target = base + self._size + offset
                    staged = buffer if copy is not None and copy(src, target, count) else None
                    window.pending.setdefault(step, {})[key] = (staged, target, count)
                    continue

                old = window.written.get(key)
                stored = buffer
                if self._overlap and not confirmed:
                    self._previous.setdefault((window.slot, key), old)
                if dst is None:
                    dst = max(old.end if old else 0, min(window.end, self.spec.width))
                elif old and old.buffer is not None:
                    if dst < old.end or (not self._generation and old.buffer is not buffer):
                        continue  # A fixed prompt window cannot mix storage formats.
                end = dst + count
                valid = old.valid if old and old.end == dst and old.buffer is buffer else 0
                if targets is not None:
                    targets.append(base + dst % self._size)
                elif copy is None:
                    stored = None
                elif confirmed:
                    # A verification can span the ring or exceed its entire capacity.
                    keep = min(count, self._size)
                    start = (end - keep) % self._size
                    first = min(keep, self._size - start)
                    src += count - keep
                    if not copy(src, base + start, first) or (
                        first < keep and not copy(src + first, base, keep - first)
                    ):
                        raise RuntimeError("Invalid verification query layout")
                elif not copy(src, base + dst % self._size, count):
                    stored = None
                window.written[key] = _Rows(stored, end, valid + count if stored else 0, step)
            if targets and buffer is not None and indices is not None:
                positions = tuple(targets)
                rows = indices.get(positions)
                if rows is None:
                    rows = indices[positions] = device_copy.upload(
                        device_copy.CopySite.KVCC_QUERY_ROWS,
                        positions,
                        dtype=torch.long,
                        device=query.device,
                    )
                dst = buffer.flat
                src = query if len(query) == len(targets) else query[: len(targets)]
                if src.element_size() == 1:
                    # index_copy_ does not support every native one-byte format.
                    dst, src = dst.view(torch.uint8), src.view(torch.uint8)
                dst.index_copy_(0, rows, src)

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
            if self._generations.get(window.request.py_request_id) is window:
                generation -= 1
        if state is None or state.generation != generation:
            return None
        required = min(self.spec.width, max(window.end, state.end))
        return state if 0 < required <= state.valid else None

    @contextmanager
    def query_window(
        self, request: LlmRequest, layer: int, *, field: str = "q"
    ) -> Iterator[torch.Tensor | None]:
        """Borrow one native field in chronological order as [tokens, local heads, stored elements]."""
        key = (layer, field)
        window = self._owner(request)
        if self._verify_width and request.is_finished and window.pending:
            # A final response can release the slot before the step-end hook.
            self._confirm((request,))
        state = self._complete_rows(window, key)
        if state is None or state.buffer is None:
            yield None
            return
        for name in self.spec.fields:
            if name != field:
                other = self._complete_rows(window, (layer, name))
                if other is None or other.end != state.end:
                    yield None
                    return
        if key not in self._events:
            raise RuntimeError("Query buffer already in use")
        event = self._events.pop(key)
        try:
            with use_buffers(event) as stream:
                rows = state.buffer.slots[window.slot]
                length = min(self.spec.width, state.end)
                start = (state.end - length) % self._size
                if start + length <= self._size:
                    yield rows if length == self._size else rows[start : start + length]
                    return
                ordered = state.buffer.ordered
                tail = self._size - start
                copy = device_copy.row_copier(
                    device_copy.CopySite.KVCC_QUERY, ordered, rows, stream
                )
                if copy is None or not copy(start, 0, tail) or not copy(0, tail, length - tail):
                    raise RuntimeError("Invalid query ring layout")
                yield ordered
        finally:
            self._events[key] = event
