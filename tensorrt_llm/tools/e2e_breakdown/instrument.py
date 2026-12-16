# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fire the points of a recording at the calls that the breakdown spec of a ModelCore names, during the recording.

:func:`instrument` wraps the ``forward`` of the ModelCore. Its call and its return start and end each forward. If the
recording is not a bracket, :func:`instrument` also wraps the layer methods and the calls of the marks of the spec
(:class:`~tensorrt_llm.tools.e2e_breakdown.spec.BreakdownSpec`). The layer methods are the ``layer_forwards`` of
each decoder layer. The calls of a layer mark are wrapped only in the layers whose modules the recording probes. For a
``torch.nn.Module``, the tool wraps the ``forward`` of the instance. A different call is replaced where the forward
reads it: on its instance, its class or its Python module. When the recording ends, the tool restores each attribute.
A bracket recording does not change the layers, so its forwards run the code of a served engine.

The points follow the segments of the spec. Outside the decoder layers, ``model_start`` runs first. A model mark ends
the running segment and starts the segment that it names. A model mark that starts
:data:`~tensorrt_llm.tools.e2e_breakdown.spec.OTHER` ends the running segment also when that segment is OTHER. The
call of a decoder layer starts its first segment without a point: ``layer_start``, or
:data:`~tensorrt_llm.tools.e2e_breakdown.spec.LAYER` in a layer whose modules are not probed. That segment starts
where the previous segment ended. In the layer, a layer mark ends the running segment and starts the segment that it
names. The return of the layer ends its last segment. Then the model segment that ran before the layer runs again.
The return of the forward ends the running segment, then :data:`FORWARD_END`. :data:`FORWARD_END` is empty unless a
mark started it.

For a spec with ``layer_calls``, the tool wraps no layer method. The entry of a layer call ends the running layer at a
point and starts the next layer, before the marks of the call. The return of a ``layers_end`` call ends the running
layer, before the marks of that return.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
import types
from collections import defaultdict
from dataclasses import dataclass, field
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import torch

from .recording import Recording, Segment
from .spec import (
    ENTRY,
    EXIT,
    FORWARD_END,
    FORWARD_START,
    LAYER,
    OTHER,
    BreakdownSpec,
    Mark,
    MarkContext,
)


@dataclass
class _Call:
    """A call the forward is timed at: the marks at its entry and its return, inside and outside the layers."""

    path: str
    layer_marks: Dict[str, List[Mark]] = field(default_factory=lambda: {ENTRY: [], EXIT: []})
    model_marks: Dict[str, List[Mark]] = field(default_factory=lambda: {ENTRY: [], EXIT: []})
    # Whether a mark of the call has a ``when``, the only reader of the call counts.
    counted: bool = False
    # Whether the call starts the next decoder layer (``layer_calls``) or its return ends the last one
    # (``layers_end``).
    starts_layer: bool = False
    ends_layers: bool = False


class _Forwards:
    """The running segment of the forward being recorded, and the points the spec's calls fire."""

    def __init__(
        self,
        recording: Recording,
        spec: Optional[BreakdownSpec],
        module_layers: Optional[AbstractSet[int]],
    ) -> None:
        self.recording = recording
        self.spec = spec
        self.module_layers = module_layers
        # The running segment; None outside a forward.
        self.running: Optional[str] = None
        self.layer: Optional[torch.nn.Module] = None
        self.layer_index: Optional[int] = None
        self.layer_kwargs: Mapping[str, Any] = {}
        self.probes_layer = False
        # The model segment that runs again after the layer.
        self.resume: Optional[str] = None
        # The calls of each counted (call, at) in the running layer, and outside the layers in the forward.
        self.layer_counts: Dict[Tuple[str, str], int] = {}
        self.model_counts: Dict[Tuple[str, str], int] = {}
        # How many calls of each path are running.
        self.depth: Dict[str, int] = {}
        # How many decoder layers the layer calls started in the forward.
        self.started_layers = 0

    def start(self, attn_metadata: Any, input_ids: Optional[torch.Tensor]) -> None:
        if self.running is not None:
            raise RuntimeError("a forward started inside another one; forwards do not nest")
        shape = (
            int(attn_metadata.num_seqs),
            int(attn_metadata.num_contexts),
            int(attn_metadata.num_tokens),
        )
        self.recording.fire(FORWARD_START, None, shape, input_ids)
        self.running = FORWARD_END if self.spec is None else self.spec.model_start
        self.layer = None
        self.model_counts.clear()
        self.depth.clear()
        self.started_layers = 0

    def end(self) -> None:
        if self.layer is not None:
            index = self.layer_index
            self.abort()
            raise RuntimeError(f"the forward returned inside decoder layer {index}")
        if self.running != FORWARD_END:
            self._fire(self.running)
        self._fire(FORWARD_END)
        self.running = None

    def abort(self) -> None:
        self.running = None
        self.layer = None
        self.depth.clear()

    def enter_layer(self, layer: torch.nn.Module, kwargs: Mapping[str, Any]) -> None:
        if self.running is None:
            return
        if self.layer is not None:
            raise RuntimeError(
                f"decoder layer {layer.layer_idx} ran inside decoder layer {self.layer_index}"
            )
        assert self.spec is not None
        self.layer, self.layer_index, self.layer_kwargs = layer, layer.layer_idx, kwargs
        self.probes_layer = self.module_layers is None or self.layer_index in self.module_layers
        self.resume = self.running
        self.running = self.spec.layer_start if self.probes_layer else LAYER
        self.layer_counts.clear()

    def exit_layer(self, layer: torch.nn.Module) -> None:
        if self.running is None or self.layer is not layer:
            return
        self._fire(self.running)
        self.running = self.resume
        self.layer = self.layer_index = None
        self.layer_kwargs = {}

    def enter_call(self, call: _Call) -> None:
        if self.running is None:
            return
        depth = self.depth
        depth[call.path] = depth.get(call.path, 0) + 1
        if call.starts_layer and depth[call.path] == 1:
            self._start_next_layer()
        self._marks(call, ENTRY)

    def exit_call(self, call: _Call, returned: bool = True) -> None:
        if self.running is None:
            return
        depth = self.depth
        if returned:
            if call.ends_layers and depth.get(call.path) == 1 and self.layer is not None:
                self.exit_layer(self.layer)
            self._marks(call, EXIT)
        depth[call.path] = depth.get(call.path, 0) - 1

    def _start_next_layer(self) -> None:
        """End the running decoder layer and start the next one, at a call of ``layer_calls``."""
        assert self.spec is not None
        if self.layer is not None:
            self.exit_layer(self.layer)
        layers = self.spec.layers
        if self.started_layers >= len(layers):
            raise RuntimeError(
                f"the forward started more decoder layers than the {len(layers)} of the breakdown spec "
                f"(layer calls {list(self.spec.layer_calls)})"
            )
        self.enter_layer(layers[self.started_layers], {})
        self.started_layers += 1

    def _marks(self, call: _Call, at: str) -> None:
        in_layer = self.layer is not None
        marks = (call.layer_marks if in_layer else call.model_marks)[at]
        if not marks:
            return
        count = 0
        if call.counted:
            counts = self.layer_counts if in_layer else self.model_counts
            key = (call.path, at)
            count = counts.get(key, 0)
            counts[key] = count + 1
        if in_layer and not self.probes_layer:
            return
        depth = self.depth
        for mark in marks:
            if mark.within is not None and not depth.get(mark.within):
                continue
            if mark.outside is not None and depth.get(mark.outside):
                continue
            if mark.when is not None and not mark.when(
                MarkContext(self.layer, self.layer_kwargs, count)
            ):
                continue
            # OTHER is the work that no mark names, so a mark that starts it ends the running OTHER too.
            if mark.opens != self.running or mark.opens == OTHER:
                self._fire(self.running)
                self.running = mark.opens

    def _fire(self, name: Optional[str]) -> None:
        assert name is not None
        self.recording.fire(name, self.layer_index if self.layer is not None else None)


def _resolve(root: Any, attributes: Sequence[str]) -> Optional[Tuple[Any, str, Any]]:
    """``(owner, name, value)`` of the dotted ``attributes`` from ``root``.

    None where one of them is missing or None.
    """
    owner = root
    for name in attributes[:-1]:
        owner = getattr(owner, name, None)
        if owner is None:
            return None
    value = getattr(owner, attributes[-1], None)
    return None if value is None else (owner, attributes[-1], value)


def _replace(stack: contextlib.ExitStack, owner: Any, name: str, value: Any) -> None:
    """Set ``owner.name`` to ``value`` until ``stack`` closes, then restore what ``owner`` itself held."""
    own = vars(owner)
    held = name in own
    previous = own.get(name)
    setattr(owner, name, value)

    def restore() -> None:
        if held:
            setattr(owner, name, previous)
        else:
            delattr(owner, name)

    stack.callback(restore)


def _wrapped(function: Callable[..., Any], call: _Call, forwards: _Forwards) -> Callable[..., Any]:
    """``function``, firing ``call``'s marks at its call and its return while a forward is recorded."""
    enter, exit_ = forwards.enter_call, forwards.exit_call

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if forwards.running is None or torch.compiler.is_compiling():
            return function(*args, **kwargs)
        enter(call)
        try:
            result = function(*args, **kwargs)
        except BaseException:
            exit_(call, False)
            raise
        exit_(call)
        return result

    return wrapper


def _layer_forward(layer: torch.nn.Module, name: str, forwards: _Forwards) -> Callable[..., Any]:
    """The method ``name`` of the decoder layer, which starts and ends the segments of the layer during a recording.

    A call of the method inside the same layer is a part of the outer call. It runs without the wrapper.
    """
    forward = getattr(layer, name)
    enter, exit_ = forwards.enter_layer, forwards.exit_layer

    @functools.wraps(forward)
    def recorded(*args: Any, **kwargs: Any) -> Any:
        if forwards.layer is layer:
            return forward(*args, **kwargs)
        enter(layer, kwargs)
        result = forward(*args, **kwargs)
        exit_(layer)
        return result

    return recorded


def _install_call(
    stack: contextlib.ExitStack, owner: Any, name: str, value: Any, call: _Call, forwards: _Forwards
) -> None:
    """Fire ``call``'s marks where the forward calls ``owner.name``, until ``stack`` closes."""
    if isinstance(value, torch.nn.Module):
        # On the module instance, which its call reaches without PyTorch's hook dispatch.
        _replace(stack, value, "forward", _wrapped(value.forward, call, forwards))
        return
    if not callable(value):
        raise TypeError(f"breakdown mark {call.path}: {type(value).__name__} is not a call")
    if isinstance(owner, type):
        # A class keeps its function's kind; a method of an instance reaches it bound.
        declared = inspect.getattr_static(owner, name)
        if isinstance(declared, staticmethod):
            value = staticmethod(_wrapped(declared.__func__, call, forwards))
        elif isinstance(declared, classmethod):
            value = classmethod(_wrapped(declared.__func__, call, forwards))
        elif isinstance(declared, types.FunctionType):
            value = _wrapped(declared, call, forwards)
        else:
            raise TypeError(
                f"breakdown mark {call.path}: a {type(declared).__name__} on a class is not a call to wrap"
            )
    else:
        value = _wrapped(value, call, forwards)
    _replace(stack, owner, name, value)


def _calls(spec: BreakdownSpec) -> Dict[str, _Call]:
    """Every call the spec names, its marks and its scopes (``within``, ``outside``), by path."""
    calls: Dict[str, _Call] = {}

    def call(path: str) -> _Call:
        root = path.split(".", 1)[0]
        if root not in ("layer", "model", "module") or "." not in path:
            raise ValueError(
                f"breakdown mark path {path!r}: a dotted path from layer., model. or module."
            )
        return calls.setdefault(path, _Call(path))

    for marks, layer in ((spec.layer_marks, True), (spec.model_marks, False)):
        for mark in marks:
            if layer and mark.opens == OTHER:
                raise ValueError(f"breakdown layer mark {mark.call}: {OTHER!r} is a model segment")
            (call(mark.call).layer_marks if layer else call(mark.call).model_marks)[mark.at].append(
                mark
            )
            for scope in (mark.within, mark.outside):
                if scope is not None:
                    call(scope)
    for path in spec.layer_calls:
        call(path).starts_layer = True
    for path in spec.layers_end:
        call(path).ends_layers = True
    if spec.layer_calls:
        rooted = sorted(path for path in calls if path.split(".", 1)[0] == "layer")
        if rooted:
            raise ValueError(
                f"breakdown mark paths {rooted}: a spec with layer_calls has no layer objects to call, so its "
                "marks name calls from model. or module."
            )
    for entry in calls.values():
        entry.counted = any(
            mark.when is not None
            for marks in (*entry.layer_marks.values(), *entry.model_marks.values())
            for mark in marks
        )
    return calls


def _install_spec(
    stack: contextlib.ExitStack,
    model: torch.nn.Module,
    spec: BreakdownSpec,
    forwards: _Forwards,
) -> None:
    """Wrap the layer methods of the decoder layers and the calls of the marks of ``spec``, until ``stack`` closes."""
    kinds = {int(index) for index in spec.layer_kinds}
    indices = [layer.layer_idx for layer in spec.layers]
    if sorted(indices) != sorted(kinds):
        raise ValueError(
            f"the breakdown spec's layers are {sorted(indices)} and its layer kinds name {sorted(kinds)}"
        )
    for layer in spec.layers:
        for name in spec.layer_forwards:
            if not callable(getattr(layer, name, None)):
                raise ValueError(
                    f"breakdown spec layer_forwards {name!r}: decoder layer {layer.layer_idx} has no such method"
                )
            _replace(stack, layer, name, _layer_forward(layer, name, forwards))
    roots = {
        "layer": list(spec.layers),
        "model": [model],
        "module": [sys.modules[type(model).__module__]],
    }
    module_layers = forwards.module_layers
    for path, call in _calls(spec).items():
        root, *attributes = path.split(".")
        named = False
        installed = set()
        for owner_root in roots[root]:
            resolved = _resolve(owner_root, attributes)
            if resolved is None:
                continue
            named = True
            # Layer marks apply in the probed layers only, so the other layers run their calls unwrapped.
            if (
                root == "layer"
                and module_layers is not None
                and owner_root.layer_idx not in module_layers
            ):
                continue
            owner, name, value = resolved
            if (id(owner), name) in installed:
                continue
            installed.add((id(owner), name))
            _install_call(stack, owner, name, value, call, forwards)
        if not named:
            raise ValueError(
                f"breakdown mark path {path!r} names nothing"
                + (" in any decoder layer" if root == "layer" else "")
            )


def _install_forward(
    stack: contextlib.ExitStack, model: torch.nn.Module, forwards: _Forwards
) -> None:
    """Start and end a recorded forward at every call of the ModelCore's ``forward``, until ``stack`` closes."""
    forward = model.forward
    signature = inspect.signature(forward)

    @functools.wraps(forward)
    def recorded(*args: Any, **kwargs: Any) -> Any:
        if torch.compiler.is_compiling():
            return forward(*args, **kwargs)
        # A forward that takes ``**kwargs`` binds its keyword arguments there, not to their names.
        arguments = {**kwargs, **signature.bind_partial(*args, **kwargs).arguments}
        attn_metadata = arguments.get("attn_metadata")
        if attn_metadata is None:
            raise RuntimeError("the ModelCore's forward was called without its attn_metadata")
        forwards.start(attn_metadata, arguments.get("input_ids"))
        try:
            outputs = forward(*args, **kwargs)
        except BaseException:
            forwards.abort()
            raise
        forwards.end()
        return outputs

    _replace(stack, model, "forward", recorded)


@contextlib.contextmanager
def instrument(
    model: torch.nn.Module,
    spec: Optional[BreakdownSpec],
    *,
    captured: bool,
    bracket: bool = False,
    module_layers: Optional[AbstractSet[int]] = None,
    start_barrier: Optional[Callable[[], None]] = None,
) -> Iterator[Recording]:
    """Record the forwards of ``model``, a ModelCore, that the body runs.

    The recording keeps the eager forwards, or with ``captured`` the forwards that CUDA graphs capture. With
    ``bracket``, it keeps only their start and end. Else it keeps the segments of ``spec``. It keeps the module
    segments only in the decoder layers ``module_layers``, or in each layer if ``module_layers`` is None. With
    ``start_barrier``, each eager forward starts after that barrier. Without a spec, a forward is one segment.
    """
    recording = Recording(captured=captured, start_barrier=start_barrier)
    forwards = _Forwards(recording, None if bracket else spec, module_layers)
    with contextlib.ExitStack() as stack:
        _install_forward(stack, model, forwards)
        if spec is not None and not bracket:
            _install_spec(stack, model, spec, forwards)
        yield recording


def check_forward(
    spec: Optional[BreakdownSpec],
    module_layers: Optional[AbstractSet[int]],
    segments: Sequence[Segment],
) -> None:
    """Raise an error if the ``segments`` of a probed forward are not the segments that ``spec`` declares.

    The forward must run each of the ``model_segments`` one time, in that sequence, and each decoder layer. Each
    layer in ``module_layers`` (each layer if None) must run one segment of each group of ``layer_segments``. Each
    other layer must run only :data:`LAYER`.
    """
    if spec is None:
        return
    model = [segment.name for segment in segments if segment.layer is None]
    positions = []
    for name in spec.model_segments:
        found = [i for i, ran in enumerate(model) if ran == name]
        if len(found) != 1:
            raise RuntimeError(
                f"the forward ran its model segment {name!r} {len(found)} times, not once (model segments "
                f"{model}): a call that the breakdown spec names does not run where the spec says"
            )
        positions.append(found[0])
    if positions != sorted(positions):
        raise RuntimeError(
            f"the forward ran its model segments {model}, not {list(spec.model_segments)} in this order"
        )
    layers: Dict[int, List[str]] = defaultdict(list)
    for segment in segments:
        if segment.layer is not None:
            layers[segment.layer].append(segment.name)
    silent = sorted(set(spec.layer_kinds) - set(layers))
    if silent:
        reached = (
            f"the layer calls {list(spec.layer_calls)}"
            if spec.layer_calls
            else f"the layer methods {list(spec.layer_forwards)}"
        )
        raise RuntimeError(
            f"decoder layers {silent} ran no segment: the forward did not reach them through {reached} of the "
            "breakdown spec"
        )
    for layer, names in sorted(layers.items()):
        if module_layers is not None and layer not in module_layers:
            if names != [LAYER]:
                raise RuntimeError(f"decoder layer {layer}, timed whole, ran segments {names}")
            continue
        for group in spec.layer_segments:
            ran = [name for name in names if name in group]
            if len(ran) != 1:
                raise RuntimeError(
                    f"decoder layer {layer} ran {ran} of {list(group)}, not one (its segments {names}): a call "
                    "that the breakdown spec names does not run where the spec says"
                )
