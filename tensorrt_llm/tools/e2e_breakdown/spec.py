# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The declarations of a forward breakdown: the segments of a ModelCore's forward and the calls where they start.

The breakdown tool (``tensorrt_llm/tools/e2e_breakdown``) times the GPU work of one whole-model forward between
named points. The code of a ModelCore holds no point. The breakdown module of a modeling_v2 target declares the
breakdown of its ModelCore. The breakdown modules are files in the directory that ``--breakdown-dir`` names
(:func:`breakdown_module`). The perf-sanity tests keep them in ``tests/integration/defs/perf/e2e_breakdown``. A
served engine does not import them. A breakdown module has these functions:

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

A spec marks only the modules whose time is a large part of the forward. A small change of a small module gives a
large change of its percentage, so a metric of that module does not show the performance of the model. The work
outside the decoder layers that no mark names is in :data:`OTHER`.

Each decoder layer is a sequence of segments from its call to its return. The segment ``layer_start`` runs first and
starts where the previous segment ended. Each layer mark ends the running segment and starts the segment that it
names. The return of the layer ends the last segment. Then the model segment that ran before the layer continues.
The tool probes the modules of some layers only. Each other layer is one segment, :data:`LAYER`. The tool does not
probe the modules of a layer kind in ``whole_kinds``.

A forward can also run its decoder layers as the iterations of a loop, without a module for each layer. Then the
spec names the calls that start a layer (``layer_calls``) and the calls whose return ends the last layer
(``layers_end``). Each layer ends where the next layer starts.

A segment holds the work that the main stream of the forward ran and waited for between the two points. Thus a mark
is a call on the main stream, at a point where the work on the auxiliary streams has joined the main stream.

The names of the segments of a layer are the coarse modules that they hold: :data:`ATTN`, :data:`MOE` or
:data:`MLP`, :data:`MHC` and :data:`COMM`. A kernel that fuses the work of two modules is in one segment. The
collectives of a module are in the segment of that module. The spec of the ModelCore tells which segment.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch

#: The point where a forward starts, its call. It ends no segment.
FORWARD_START = "start"
#: The point where a forward ends, its return. It is also the name of the segment that it ends.
FORWARD_END = "end"
#: The model work that no mark gives a segment of its own, for example the embedding and the LM head. A forward
#: starts with this segment, unless its spec names a different ``model_start``. A model mark that starts OTHER ends
#: the running segment, also when that segment is OTHER. Thus such a mark can end small work before a decoder layer.
#: Else that work is a part of the first segment of the layer. The report adds all of OTHER and the
#: :data:`FORWARD_END` segment together, and gives them no summary metric.
OTHER = "other"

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

#: The breakdown modules that :func:`breakdown_module` loaded, by the path of their file.
_LOADED: Dict[str, ModuleType] = {}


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
    ends and ``opens`` starts. If ``opens`` runs already, the mark does nothing, but a mark that starts :data:`OTHER`
    always ends the running segment. Only a model mark can start OTHER. ``call`` is a dotted path from a root:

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

    A forward that runs its layers as the iterations of a loop has no layer methods. Its spec names ``layer_calls``
    instead of ``layer_forwards``. These are calls with the paths of a mark. The k-th call of one of them in a
    forward ends the running layer and starts ``layers[k]``. The return of a call of ``layers_end`` ends the running
    layer. The layer marks of such a spec name calls from ``model.`` or ``module.``, because its layers are not
    objects that the forward calls. Each item of ``layers`` has a ``layer_idx``, and the ``when`` of a mark reads it
    as :attr:`MarkContext.layer`.

    ``layer_kinds`` maps the index of each layer to its kind. The layers of one kind have one structure. The tool
    reports them together and probes the modules of a few layers of each kind. It times each layer of a kind in
    ``whole_kinds`` as one segment, because the modules of these layers take too little time. ``layer_marks`` and
    ``model_marks`` are the marks inside and outside the layers. ``layer_start`` and ``model_start`` are the segments
    that run first in a probed layer and in the forward.

    The tool checks each probed forward against two declarations. ``model_segments`` are the model segments that the
    forward must run exactly one time each, in this sequence. Other segments can run between them. ``layer_segments``
    are groups of segments. Each probed layer must run exactly one segment of each group.
    """

    layers: Sequence[torch.nn.Module]
    layer_kinds: Mapping[int, str]
    layer_marks: Sequence[Mark] = ()
    model_marks: Sequence[Mark] = ()
    layer_start: str = MHC
    model_start: str = OTHER
    model_segments: Sequence[str] = ()
    layer_segments: Sequence[Tuple[str, ...]] = ()
    layer_forwards: Sequence[str] = ("forward",)
    layer_calls: Sequence[str] = ()
    layers_end: Sequence[str] = ()
    whole_kinds: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.layer_calls and self.layer_forwards:
            raise ValueError("a breakdown spec names layer_forwards or layer_calls, not both")
        if bool(self.layer_calls) != bool(self.layers_end):
            raise ValueError("a breakdown spec names layer_calls and layers_end together")


def breakdown_module(model: torch.nn.Module, breakdown_dir: Optional[str]) -> Optional[ModuleType]:
    """The breakdown module of the ModelCore ``model`` in ``breakdown_dir``, or None if it has none.

    The class of a ModelCore is in the package of its target. The last two names of that package are the family and
    the target. The breakdown module of the target is the file ``<breakdown_dir>/<family>/<target>.py``. Each file
    loads one time.
    """
    if breakdown_dir is None:
        return None
    target = type(model).__module__.split(".")[:-1][-2:]
    if len(target) < 2:
        return None
    path = os.path.realpath(os.path.join(breakdown_dir, *target) + ".py")
    module = _LOADED.get(path)
    if module is not None or not os.path.isfile(path):
        return module
    name = f"_e2e_breakdown_{len(_LOADED)}__{'__'.join(target)}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the breakdown module {path}")
    module = importlib.util.module_from_spec(spec)
    # The module is in sys.modules while it runs, as an imported module is.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    _LOADED[path] = module
    return module
