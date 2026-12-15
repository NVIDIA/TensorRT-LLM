# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The declarations of a forward breakdown: the segments of a ModelCore's forward and the calls where they start.

The breakdown tool (``tensorrt_llm/tools/e2e_breakdown``) times the GPU work of one whole-model forward between
named points. The code of a ModelCore holds no point. A ModelCore declares its breakdown in its breakdown module,
the file ``e2e_breakdown.py`` beside its ``modeling.py`` (:func:`breakdown_module`). A served engine does not import
that file. The breakdown module has these functions:

* ``breakdown_spec(model)`` returns the :class:`BreakdownSpec` of the ModelCore ``model``. The spec names the calls
  of the forward where a segment starts (:class:`Mark`).
* ``initialize_dummy_state(model, seed)`` is optional. Under ``load_format: DUMMY``, the tool calls it after the
  engine fills the weights. It gives the weights the values and the derived state that the forward needs.

While the tool records, it wraps the calls that the spec names and the ``forward`` of the ModelCore. At each point,
a one-thread kernel writes the global nanosecond timer of the GPU. When the recording ends, the tool removes each
wrapper. Thus, outside the tool, the engine runs the forward as written.

A forward runs from :data:`FORWARD_START`, its call, to :data:`FORWARD_END`, its return. Outside the decoder layers,
the segment ``model_start`` runs first. Each model mark ends the running segment and starts the segment that it
names. The return of the forward ends the running segment. If the last mark started :data:`FORWARD_END`, that
segment is the last. Else the forward ends with an empty :data:`FORWARD_END`.

Each decoder layer is a sequence of segments from its call to its return. The segment ``layer_start`` runs first and
starts where the previous segment ended. Each layer mark ends the running segment and starts the segment that it
names. The return of the layer ends the last segment. Then the model segment that ran before the layer continues.
The tool probes the modules of some layers only. Each other layer is one segment, :data:`LAYER`.

A segment holds the work that the main stream of the forward ran and waited for between the two points. Thus a mark
is a call on the main stream, at a point where the work on the auxiliary streams has joined the main stream.

The names of the segments of a layer are the coarse modules that they hold: :data:`ATTN`, :data:`MOE` or
:data:`MLP`, :data:`MHC` and :data:`COMM`. A kernel that fuses the work of two modules is in one segment. The
collectives of a module are in the segment of that module. The spec of the ModelCore tells which segment.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import torch

#: The point where a forward starts, its call. It ends no segment.
FORWARD_START = "start"
#: The point where a forward ends, its return. It is also the name of the segment that it ends.
FORWARD_END = "end"
#: The model segment that a forward starts with, unless its spec names a different segment.
EMBED = "embed"

#: The names of the segments of a decoder layer. ATTN is the attention mixer: softmax, sparse or linear attention,
#: with its projections.
ATTN = "attn"
#: A mixture-of-experts block.
MOE = "moe"
#: A dense MLP.
MLP = "mlp"
#: Residual mixing (hyper-connections or attention residuals), with the norm that the mixing fuses.
MHC = "mhc"
#: A collective that the layer runs between two modules.
COMM = "comm"
#: A full decoder layer whose modules the tool does not probe.
LAYER = "layer"

#: A mark at the start of its call (:attr:`Mark.at`).
ENTRY = "entry"
#: A mark at the return of its call (:attr:`Mark.at`).
EXIT = "exit"

#: The name of the breakdown module of a ModelCore, in the package of the class of the ModelCore.
BREAKDOWN_MODULE = "e2e_breakdown"


@dataclass(frozen=True)
class MarkContext:
    """Where the call of a mark runs.

    ``layer`` is the decoder layer that runs the call, or None for a model mark. ``layer_kwargs`` holds the keyword
    arguments of the call of that layer. ``count`` is how many times the forward reached the same call and ``at``
    before. It counts in this layer, or in this forward for a model mark.
    """

    layer: Optional[torch.nn.Module]
    layer_kwargs: Mapping[str, Any]
    count: int


@dataclass(frozen=True)
class Mark:
    """A call where a segment of the forward starts.

    Where the forward calls ``call`` (``at`` :data:`ENTRY`) or returns from it (:data:`EXIT`), the running segment
    ends and ``opens`` starts. If ``opens`` runs already, the mark does nothing. ``call`` is a dotted path from a
    root:

    * ``layer.``: an attribute of a decoder layer;
    * ``model.``: an attribute of the ModelCore;
    * ``module.``: an attribute of the Python module of the class of the ModelCore: a function, or a method of a class.

    For a ``torch.nn.Module``, the tool wraps the ``forward`` of that instance. For a different value, the tool wraps
    the attribute where the forward reads it. Thus an attribute of an instance covers the calls through that
    instance. A function of a Python module covers the calls that read its name in that module.

    ``within`` and ``outside`` are calls with the same paths. The mark applies only while that call runs, or never
    while it runs. The tool calls ``when`` with the :class:`MarkContext` of the call. The mark applies where ``when``
    returns True. A layer mark applies only in the probed decoder layers. A model mark applies only outside the
    decoder layers.
    """

    call: str
    at: str
    opens: str
    within: Optional[str] = None
    outside: Optional[str] = None
    when: Optional[Callable[[MarkContext], bool]] = None

    def __post_init__(self) -> None:
        if self.at not in (ENTRY, EXIT):
            raise ValueError(f"Mark.at is {ENTRY!r} or {EXIT!r}, not {self.at!r}")


@dataclass(frozen=True)
class BreakdownSpec:
    """The forward breakdown of a ModelCore, as the ``breakdown_spec`` of its breakdown module returns it.

    ``layers`` are the decoder layers. The index of a layer is its ``layer_idx``. ``layer_forwards`` names the methods
    that run a layer. The tool wraps each of these methods on each layer. Thus the forward must call them through the
    layer, as ``layer(...)`` or ``layer.<method>(...)``. A call of one of these methods inside the same layer runs as
    a part of the outer call.

    ``layer_kinds`` maps the index of each layer to its kind. The layers of one kind have one structure. The tool
    reports them together and probes the modules of a few layers of each kind. ``layer_marks`` and ``model_marks``
    are the marks inside and outside the layers. ``layer_start`` and ``model_start`` are the segments that run first
    in a probed layer and in the forward.

    The tool checks each probed forward against two declarations. ``model_segments`` are the model segments that the
    forward must run exactly one time each, in this sequence. Other segments can run between them. ``layer_segments``
    are groups of segments. Each probed layer must run exactly one segment of each group.
    """

    layers: Sequence[torch.nn.Module]
    layer_kinds: Mapping[int, str]
    layer_marks: Sequence[Mark] = ()
    model_marks: Sequence[Mark] = ()
    layer_start: str = MHC
    model_start: str = EMBED
    model_segments: Sequence[str] = ()
    layer_segments: Sequence[Tuple[str, ...]] = ()
    layer_forwards: Sequence[str] = ("forward",)


def breakdown_module(model: torch.nn.Module) -> Optional[ModuleType]:
    """The breakdown module of the ModelCore ``model``, or None if the ModelCore has no breakdown module.

    The breakdown module is :data:`BREAKDOWN_MODULE` in the package of the class of ``model``.
    """
    package = type(model).__module__.rpartition(".")[0]
    if not package:
        return None
    name = f"{package}.{BREAKDOWN_MODULE}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return None
