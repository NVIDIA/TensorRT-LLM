# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward breakdown probes: the GPU time between named points of one whole-model forward.

A ModelCore opens its forward with :func:`forward_start`, closes it with :func:`forward_end` and
marks points in between with :func:`probe`. Outside a :func:`recording` the three return at once
and launch nothing, so a served engine runs exactly the work it runs without them. Inside a
recording each probe launches a one-thread kernel on the current stream that writes the GPU's
global nanosecond timer (``%globaltimer``) into the recording's next slot: the time the stream
reached the probe. An eager forward writes its slots once. Under CUDA graph capture the kernel
becomes a node of the graph, so every replay rewrites the same slots and a decode step's
breakdown is read after each replay. The recording must outlive the graphs captured into it.

Each probe ends the segment it names; the segment starts at the previous probe of the same
forward. :data:`FORWARD_START` ends no segment, and :data:`FORWARD_END` ends the segment after
the forward's last named probe. Probes must be placed on the forward's main stream, where the
work the forward forks to auxiliary streams has joined back; a segment then holds everything the
stream waited for between its two probes. Work that a sublayer leaves running on another stream
joins, and is counted, in the segment of the probe that follows the join.

A decoder layer's probes sit between the coarse modules it calls, never inside a module's own
forward or a fused kernel, and each names the module its segment ends with: :data:`ATTN`,
:data:`MOE` or :data:`MLP`, :data:`MHC` (residual mixing, hyper-connections or attention
residuals, with the norm fused into it) and :data:`COMM` (a collective the layer itself runs
between two modules). A kernel that fuses work of two modules is counted in one segment, and a
module's own collectives in its segment; the ModelCore's comments say which. A layer's last
probe is :func:`layer_end`, at the layer's end.

The probes are not free, which is why only the breakdown tool records them: each one is a
kernel launch eagerly and a kernel node in a graph, and it serializes the two kernels around it,
so a programmatic dependent launch (PDL) across a probe loses its overlap. A ``bracket``
recording fires only the start and end probes; its forward time is the reference the probed
forward is compared against. A recording can also probe the modules of some layers only
(``module_layers``): every other layer fires just its :func:`layer_end`, which then ends
:data:`LAYER`, the whole layer. Every layer still gets its time, from a fraction of the probes.

A ModelCore may also define ``breakdown_layer_kinds()``, a ``{layer: kind}`` map of every decoder
layer that groups the layers of one structure: the breakdown tool
(``tensorrt_llm/tools/e2e_breakdown``) reports the layers of each kind together and probes the
modules of a few of them.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import AbstractSet, Any, Dict, FrozenSet, Iterator, List, Optional, Tuple

import torch

#: The probe a forward starts with (:func:`forward_start`). It ends no segment.
FORWARD_START = "start"
#: The probe a forward ends with (:func:`forward_end`).
FORWARD_END = "end"

#: The names of a decoder layer's segments: the attention mixer (softmax, sparse or linear
#: attention, with its projections).
ATTN = "attn"
#: A mixture-of-experts block.
MOE = "moe"
#: A dense MLP.
MLP = "mlp"
#: Residual mixing (hyper-connections or attention residuals) and the norm fused into it.
MHC = "mhc"
#: A collective the layer runs between two modules.
COMM = "comm"
#: A whole decoder layer, whose modules the recording does not probe (:func:`layer_end`).
LAYER = "layer"

#: Probe slots of one recording: enough for a few dozen forwards of a model with hundreds of layers.
DEFAULT_CAPACITY = 1 << 15


@dataclass(frozen=True)
class ProbePoint:
    """One probe as it fired: its name, its decoder layer (None for a model-level probe), the CUDA
    stream it was recorded on, and for :data:`FORWARD_START` the step's ``(requests, context
    requests, tokens)``."""

    name: str
    layer: Optional[int]
    stream: int
    shape: Optional[Tuple[int, int, int]] = None


@dataclass(frozen=True)
class Segment:
    """The time from the previous probe of the forward to the probe that names this segment."""

    name: str
    layer: Optional[int]
    ms: float


@dataclass(frozen=True)
class RecordedForward:
    """The probes of one forward: its shape and the indices of its probes in the recording, from
    its :data:`FORWARD_START` to its :data:`FORWARD_END`."""

    shape: Tuple[int, int, int]
    indices: Tuple[int, ...]


class Recording:
    """The probes the forwards inside one :func:`recording` fired, with their timestamp slots.

    ``captured=False`` keeps the probes of eager forwards and ignores those fired while the current
    stream captures a CUDA graph; ``captured=True`` keeps only the captured ones, so a capture call
    that also runs eager warmup forwards records just the graphs' probes. ``bracket=True`` keeps
    only :data:`FORWARD_START` and :data:`FORWARD_END`. ``module_layers`` are the decoder layers
    whose module probes fire, every layer's when None (see :func:`recorded_name`).
    """

    def __init__(
        self,
        *,
        captured: bool,
        bracket: bool = False,
        module_layers: Optional[AbstractSet[int]] = None,
        capacity: int = DEFAULT_CAPACITY,
    ):
        from tensorrt_llm.bindings.internal.runtime import record_global_timer

        self.captured = captured
        self.bracket = bracket
        self.module_layers: Optional[FrozenSet[int]] = (
            None if module_layers is None else frozenset(module_layers)
        )
        self.points: List[ProbePoint] = []
        self._capacity = capacity
        self._stamps = torch.zeros(capacity, dtype=torch.int64, device="cuda")
        self._input_ids: Dict[int, torch.Tensor] = {}
        self._record_global_timer = record_global_timer

    def _fire(
        self,
        name: str,
        layer: Optional[int],
        shape: Optional[Tuple[int, int, int]] = None,
        input_ids: Optional[torch.Tensor] = None,
        *,
        ends_layer: bool = False,
    ) -> None:
        if torch.cuda.is_current_stream_capturing() != self.captured:
            return
        if self.bracket and name not in (FORWARD_START, FORWARD_END):
            return
        recorded = recorded_name(
            name, layer, ends_layer=ends_layer, module_layers=self.module_layers
        )
        if recorded is None:
            return
        name = recorded
        index = len(self.points)
        if index >= self._capacity:
            raise RuntimeError(
                f"more than {self._capacity} probes fired in one recording; record fewer forwards"
            )
        stream = torch.cuda.current_stream()
        self._record_global_timer(self._stamps.data_ptr() + 8 * index, stream)
        self.points.append(ProbePoint(name, layer, stream.cuda_stream, shape))
        if input_ids is not None:
            self._input_ids[index] = input_ids

    def forwards(self) -> List[RecordedForward]:
        """The recording's complete forwards in firing order (see :func:`split_forwards`)."""
        return split_forwards(self.points)

    def input_ids(self, forward: RecordedForward) -> Optional[torch.Tensor]:
        """The input token ids the forward was called with, if its ModelCore passed them to
        :func:`forward_start`. Under capture this is the graph's static input buffer, which holds
        the ids of the latest replay; eagerly it is valid until the engine's next step."""
        return self._input_ids.get(forward.indices[0])

    def reset(self) -> None:
        """Zero every timestamp slot, on the current stream.

        A forward then holds timestamps again (:meth:`stamped`) only once it runs: after ``reset``,
        a CUDA graph replay rewrites the slots of the forwards captured into that graph and of no
        other.
        """
        self._stamps.zero_()

    def stamped(self) -> List[RecordedForward]:
        """The forwards whose start and end slots hold timestamps; waits for the GPU."""
        torch.cuda.synchronize()
        stamps = self._stamps[: len(self.points)].tolist()
        return [
            forward
            for forward in self.forwards()
            if stamps[forward.indices[0]] and stamps[forward.indices[-1]]
        ]

    def timestamps_ns(self, forward: RecordedForward) -> List[int]:
        """The forward's timestamps in nanoseconds; waits for the GPU.

        After a CUDA graph replay they are that replay's.
        """
        torch.cuda.synchronize()
        first, last = forward.indices[0], forward.indices[-1]
        stamps = self._stamps[first : last + 1].tolist()
        return [stamps[i - first] for i in forward.indices]

    def segments(self, forward: RecordedForward) -> List[Segment]:
        """The forward's segments, in forward order; waits for the GPU."""
        points = [self.points[i] for i in forward.indices]
        return segments_of(points, self.timestamps_ns(forward))


def recorded_name(
    name: str,
    layer: Optional[int],
    *,
    ends_layer: bool,
    module_layers: Optional[AbstractSet[int]],
) -> Optional[str]:
    """The segment a probe ends in a recording that probes the modules of ``module_layers`` (every
    layer's when None), or None where it does not fire.

    A model-level probe and the probes of those layers end the segment they name. In any other
    layer only the layer's :func:`layer_end` (``ends_layer``) fires: it ends :data:`LAYER`, the
    whole layer.
    """
    if layer is None or module_layers is None or layer in module_layers:
        return name
    return LAYER if ends_layer else None


def split_forwards(points: List[ProbePoint]) -> List[RecordedForward]:
    """The complete forwards among ``points``: each runs from a :data:`FORWARD_START` to the next
    :data:`FORWARD_END`. Probes outside such a pair belong to no forward and are dropped."""
    forwards: List[RecordedForward] = []
    current: Optional[List[int]] = None
    for index, point in enumerate(points):
        if point.layer is None and point.name == FORWARD_START:
            current = [index]
        elif current is not None:
            current.append(index)
            if point.layer is None and point.name == FORWARD_END:
                forwards.append(RecordedForward(points[current[0]].shape, tuple(current)))
                current = None
    return forwards


def segments_of(points: List[ProbePoint], stamps_ns: List[int]) -> List[Segment]:
    """The segments of one forward from its probes, :data:`FORWARD_START` first, and their
    timestamps in nanoseconds."""
    if len(points) != len(stamps_ns):
        raise ValueError(f"{len(points)} probes, {len(stamps_ns)} timestamps")
    if not points or points[0].layer is not None or points[0].name != FORWARD_START:
        raise ValueError(f"a forward starts with the {FORWARD_START!r} probe")
    streams = {point.stream for point in points}
    if len(streams) != 1:
        raise RuntimeError(
            f"the forward's probes fired on {len(streams)} CUDA streams; place every probe on the "
            "forward's main stream"
        )
    return [
        Segment(point.name, point.layer, (stamps_ns[i] - stamps_ns[i - 1]) / 1e6)
        for i, point in enumerate(points)
        if i > 0
    ]


_active: Optional[Recording] = None


def probe(name: str, layer: Optional[int] = None) -> None:
    """End the segment ``name`` (of decoder layer ``layer``, or of the model when None) here.

    A no-op outside a :func:`recording` and while ``torch.compile`` traces.
    """
    recording_ = _active
    if recording_ is None or torch.compiler.is_compiling():
        return
    recording_._fire(name, layer)


def layer_end(name: str, layer: int) -> None:
    """End decoder layer ``layer`` here, the end of its segment ``name``: the layer's last probe.

    Where the recording probes the layer's modules it ends ``name``; elsewhere it is the layer's
    only probe and ends :data:`LAYER`, the whole layer. A no-op outside a :func:`recording` and
    while ``torch.compile`` traces.
    """
    recording_ = _active
    if recording_ is None or torch.compiler.is_compiling():
        return
    recording_._fire(name, layer, ends_layer=True)


def forward_start(attn_metadata: Any, input_ids: Optional[torch.Tensor] = None) -> None:
    """Open a forward: the :data:`FORWARD_START` probe, tagged with the step's ``(requests, context
    requests, tokens)`` from ``attn_metadata``, by which a recording tells its forwards apart.
    ``input_ids``, the forward's input token ids, lets the breakdown tool check the tokens it fed
    (:meth:`Recording.input_ids`)."""
    recording_ = _active
    if recording_ is None or torch.compiler.is_compiling():
        return
    shape = (
        int(attn_metadata.num_seqs),
        int(attn_metadata.num_contexts),
        int(attn_metadata.num_tokens),
    )
    recording_._fire(FORWARD_START, None, shape, input_ids)


def forward_end() -> None:
    """Close the forward :func:`forward_start` opened: the :data:`FORWARD_END` probe."""
    probe(FORWARD_END)


def is_recording() -> bool:
    """Whether the probes currently record."""
    return _active is not None


@contextlib.contextmanager
def recording(
    *,
    captured: bool,
    bracket: bool = False,
    module_layers: Optional[AbstractSet[int]] = None,
    capacity: int = DEFAULT_CAPACITY,
) -> Iterator[Recording]:
    """Record the probes the body's forwards fire: the eager ones, or with ``captured`` the ones
    captured into CUDA graphs; with ``bracket`` only their start and end; with ``module_layers``
    the module probes of those decoder layers only. Recordings do not nest."""
    global _active
    if _active is not None:
        raise RuntimeError("a breakdown recording is already active")
    rec = Recording(
        captured=captured, bracket=bracket, module_layers=module_layers, capacity=capacity
    )
    _active = rec
    try:
        yield rec
    finally:
        _active = None
