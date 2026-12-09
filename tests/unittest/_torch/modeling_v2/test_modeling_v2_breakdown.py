# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The forward breakdown probes of ``tensorrt_llm/_torch/modeling_v2/breakdown.py``.

The device-free cases check how a recording's probes split into forwards and segments, which
probes fire where a recording probes the modules of some layers only, and that the probes do
nothing outside a recording. The GPU cases check the timestamps of an eager forward and of a
forward captured into a CUDA graph, which every replay of the graph rewrites.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2 import breakdown
from tensorrt_llm._torch.modeling_v2.breakdown import (
    FORWARD_END,
    FORWARD_START,
    LAYER,
    ProbePoint,
    RecordedForward,
    Segment,
)

_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# GPU work between two probes: a few milliseconds on any recent GPU.
_SLEEP_CYCLES = 10_000_000


def _point(name, layer=None, stream=7, shape=None):
    return ProbePoint(name, layer, stream, shape)


def _metadata(num_seqs, num_contexts, num_tokens):
    return types.SimpleNamespace(
        num_seqs=num_seqs, num_contexts=num_contexts, num_tokens=num_tokens
    )


def _forward(metadata, input_ids=None):
    """A forward with one busy segment (``mixer``) and one empty one (``mlp``) in layer 0."""
    breakdown.forward_start(metadata, input_ids)
    torch.cuda._sleep(_SLEEP_CYCLES)
    breakdown.probe("mixer", 0)
    breakdown.layer_end("mlp", 0)
    breakdown.forward_end()


def _layers_forward(metadata, num_layers):
    """A forward of ``num_layers`` layers, each a ``mixer`` and an ``mlp`` segment."""
    breakdown.forward_start(metadata)
    breakdown.probe("embed")
    for layer in range(num_layers):
        breakdown.probe("mixer", layer)
        breakdown.layer_end("mlp", layer)
    breakdown.forward_end()


@pytest.mark.cpu_only
def test_split_forwards_keeps_the_complete_forwards():
    points = [
        _point("mlp", 0),  # before any forward
        _point(FORWARD_START, shape=(2, 0, 2)),
        _point("mixer", 0),
        _point(FORWARD_END, 0),  # a layer's segment named "end" does not end the forward
        _point(FORWARD_END),
        _point(FORWARD_START, shape=(1, 1, 8)),
        _point("mixer", 0),  # this forward never ends: the next start drops it
        _point(FORWARD_START, shape=(4, 0, 4)),
        _point(FORWARD_END),
        _point("lm_head"),  # after the last forward
    ]
    assert breakdown.split_forwards(points) == [
        RecordedForward((2, 0, 2), (1, 2, 3, 4)),
        RecordedForward((4, 0, 4), (7, 8)),
    ]


@pytest.mark.cpu_only
def test_segments_of_one_forward():
    points = [
        _point(FORWARD_START, shape=(1, 0, 1)),
        _point("mixer", 0),
        _point("mlp", 0),
        _point("lm_head"),
        _point(FORWARD_END),
    ]
    stamps = [1_000_000, 1_250_000, 3_250_000, 3_300_000, 3_400_000]
    segments = breakdown.segments_of(points, stamps)
    assert [(s.name, s.layer) for s in segments] == [
        ("mixer", 0),
        ("mlp", 0),
        ("lm_head", None),
        (FORWARD_END, None),
    ]
    assert [s.ms for s in segments] == pytest.approx([0.25, 2.0, 0.05, 0.1])
    assert isinstance(segments[0], Segment)


@pytest.mark.cpu_only
def test_segments_of_rejects_what_is_not_one_forward_on_one_stream():
    start = _point(FORWARD_START, shape=(1, 0, 1))
    with pytest.raises(ValueError, match="2 probes, 1 timestamps"):
        breakdown.segments_of([start, _point(FORWARD_END)], [0])
    with pytest.raises(ValueError, match="starts with"):
        breakdown.segments_of([_point("mixer", 0), _point(FORWARD_END)], [0, 1])
    with pytest.raises(RuntimeError, match="2 CUDA streams"):
        breakdown.segments_of([start, _point(FORWARD_END, stream=8)], [0, 1])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "name, layer, ends_layer, module_layers, recorded",
    [
        # Model-level probes and the probes of the module-probed layers end their segments.
        ("embed", None, False, {1}, "embed"),
        ("mixer", 1, False, {1}, "mixer"),
        ("mlp", 1, True, {1}, "mlp"),
        ("mixer", 0, False, None, "mixer"),
        # In any other layer only the layer's end fires, and it ends the whole layer.
        ("mixer", 0, False, {1}, None),
        ("mlp", 0, True, {1}, LAYER),
        ("mlp", 0, True, frozenset(), LAYER),
    ],
)
def test_recorded_name(name, layer, ends_layer, module_layers, recorded):
    assert (
        breakdown.recorded_name(name, layer, ends_layer=ends_layer, module_layers=module_layers)
        == recorded
    )


@pytest.mark.cpu_only
def test_probes_do_nothing_outside_a_recording():
    assert not breakdown.is_recording()
    # The metadata is not read and nothing runs on a device: there may be none.
    breakdown.forward_start(object())
    breakdown.probe("mixer", 0)
    breakdown.layer_end("mlp", 0)
    breakdown.forward_end()
    assert not breakdown.is_recording()


@_needs_gpu
def test_eager_recording():
    input_ids = torch.arange(4, device="cuda")
    with breakdown.recording(captured=False) as recording:
        assert breakdown.is_recording()
        _forward(_metadata(2, 0, 4), input_ids)
    assert not breakdown.is_recording()

    [forward] = recording.forwards()
    assert forward.shape == (2, 0, 4)
    assert recording.input_ids(forward) is input_ids
    assert recording.stamped() == [forward]
    segments = recording.segments(forward)
    assert [(s.name, s.layer) for s in segments] == [
        ("mixer", 0),
        ("mlp", 0),
        (FORWARD_END, None),
    ]
    assert all(s.ms >= 0 for s in segments)
    stamps = recording.timestamps_ns(forward)
    assert sum(s.ms for s in segments) == pytest.approx((stamps[-1] - stamps[0]) / 1e6)


@_needs_gpu
@pytest.mark.parametrize(
    "module_layers, layer_segments",
    [
        (None, [("mixer", 0), ("mlp", 0), ("mixer", 1), ("mlp", 1), ("mixer", 2), ("mlp", 2)]),
        ({1}, [(LAYER, 0), ("mixer", 1), ("mlp", 1), (LAYER, 2)]),
        (set(), [(LAYER, 0), (LAYER, 1), (LAYER, 2)]),
    ],
)
def test_recording_probes_the_modules_of_module_layers(module_layers, layer_segments):
    with breakdown.recording(captured=False, module_layers=module_layers) as recording:
        _layers_forward(_metadata(1, 0, 1), num_layers=3)
    [forward] = recording.forwards()
    assert [(s.name, s.layer) for s in recording.segments(forward)] == [
        ("embed", None),
        *layer_segments,
        (FORWARD_END, None),
    ]


@_needs_gpu
def test_bracket_recording_keeps_the_start_and_the_end():
    with breakdown.recording(captured=False, bracket=True) as recording:
        _forward(_metadata(1, 1, 8))
    [forward] = recording.forwards()
    assert [(s.name, s.layer) for s in recording.segments(forward)] == [(FORWARD_END, None)]


@_needs_gpu
def test_captured_forward_is_rewritten_by_every_replay():
    graph = torch.cuda.CUDAGraph()
    with breakdown.recording(captured=True) as recording:
        # Eager forwards are not recorded, as the eager forwards of a graph warmup.
        _forward(_metadata(1, 0, 1))
        with torch.cuda.graph(graph):
            _forward(_metadata(8, 0, 8))
    [forward] = recording.forwards()
    assert forward.shape == (8, 0, 8)
    assert [(s.name, s.layer) for s in recording.segments(forward)] == [
        ("mixer", 0),
        ("mlp", 0),
        (FORWARD_END, None),
    ]

    # Capturing runs nothing, so no forward holds timestamps before a replay.
    recording.reset()
    assert recording.stamped() == []
    graph.replay()
    assert recording.stamped() == [forward]
    first = recording.timestamps_ns(forward)
    graph.replay()
    second = recording.timestamps_ns(forward)
    assert second[0] > first[-1]
    # A replay launches every kernel at once, so no host pause falls between two probes: the busy
    # segment holds the sleep, the empty ones only a probe.
    segments = recording.segments(forward)
    assert segments[0].ms > max(segments[1].ms, segments[2].ms)


@_needs_gpu
def test_eager_recording_ignores_captured_probes():
    graph = torch.cuda.CUDAGraph()
    with breakdown.recording(captured=False) as recording:
        with torch.cuda.graph(graph):
            _forward(_metadata(8, 0, 8))
    assert recording.points == []


@_needs_gpu
def test_recordings_do_not_nest_and_have_a_capacity():
    with breakdown.recording(captured=False):
        with pytest.raises(RuntimeError, match="already active"):
            with breakdown.recording(captured=True):
                pass
    assert not breakdown.is_recording()

    with breakdown.recording(captured=False, capacity=2):
        breakdown.forward_start(_metadata(1, 0, 1))
        breakdown.probe("mixer", 0)
        with pytest.raises(RuntimeError, match="more than 2 probes"):
            breakdown.forward_end()
