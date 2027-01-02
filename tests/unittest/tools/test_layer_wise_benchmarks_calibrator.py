# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay-window and replay-shape checks of the layer-wise benchmarks Calibrator.

No GPU and no nsys: these read the replay database and nothing else. They live
apart from test_layer_wise_benchmarks.py, which is the nsys integration suite --
its module-scoped autouse fixture skips that whole module when nsys cannot trace
CUDA, which is the right answer for a trace-and-parse test and the wrong one for
these.

The calibrator is built by hand rather than through Calibrator.init(), which
cannot be used here: _init_replay_mode() decodes every record and moves the slots
to CUDA.
"""

from collections import UserDict
from collections.abc import Mapping
from inspect import unwrap
from typing import Iterable

import pytest
import torch

from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import (
    Calibrator,
    Mode,
    NoDecoderLayers,
    _decoder_layers,
)

pytestmark = pytest.mark.cpu_only


class _ScanCapped(dict):
    """A replay database that raises once it has been probed `cap` times."""

    def __init__(self, entries: dict, cap: int) -> None:
        super().__init__(entries)
        self._cap = cap
        self._probes = 0

    def __contains__(self, key: object) -> bool:
        self._probes += 1
        if self._probes > self._cap:
            raise AssertionError(f"scanned more than {self._cap} times")
        return super().__contains__(key)


def _replay_calibrator(
    iterations: Iterable[int],
    tokens: int = 32,
    top_k: int = 6,
    layers: int = 4,
) -> Calibrator:
    calibrator = Calibrator()
    calibrator.mode = Mode.REPLAY
    calibrator._replay_db = {
        i: {
            "metadata": [
                {
                    "layer_idx": k,
                    "num_slots": 256,
                    "token_selected_slots_shape": [tokens, top_k],
                }
                for k in range(layers)
            ]
        }
        for i in iterations
    }
    return calibrator


def test_missing_replay_iterations_none_when_the_window_fits() -> None:
    calibrator = _replay_calibrator(range(100, 126))
    assert calibrator.get_missing_replay_iterations(105, 125) == (0, [])
    assert calibrator.get_missing_replay_iterations(100, 125) == (0, [])


def test_missing_replay_iterations_past_the_end() -> None:
    calibrator = _replay_calibrator(range(100, 126))
    assert calibrator.get_missing_replay_iterations(124, 128) == (3, [126, 127, 128])
    assert calibrator.get_missing_replay_iterations(0, 3) == (4, [0, 1, 2, 3])


def test_missing_replay_iterations_sees_a_hole() -> None:
    """Report the case a first/last comparison cannot answer.

    get_replay_iteration_range() raises on a non-contiguous calibration, so a bounds
    check has nothing to compare against and the KeyError comes back at pre_step().
    A window that stays inside one contiguous run is still legal and must pass.
    """
    calibrator = _replay_calibrator(list(range(100, 111)) + list(range(113, 126)))
    assert calibrator.get_missing_replay_iterations(113, 125) == (0, [])
    assert calibrator.get_missing_replay_iterations(105, 125) == (2, [111, 112])


def test_missing_replay_iterations_counts_more_than_it_names() -> None:
    """The count is the whole answer; the examples are capped at `limit`."""
    calibrator = _replay_calibrator(range(100, 126))
    assert calibrator.get_missing_replay_iterations(126, 200) == (
        75,
        [126, 127, 128, 129, 130, 131, 132, 133],
    )
    assert calibrator.get_missing_replay_iterations(126, 200, limit=2) == (75, [126, 127])


def test_missing_replay_iterations_is_bounded_by_the_pack() -> None:
    """A fat-fingered window has to stay cheap.

    --replay-stop-iter is a bare `type=int`, so 1000000000 is one keystroke away.
    Enumerating that window costs tens of gigabytes and takes the box down before
    run.py can print the error this check exists to give.
    """
    calibrator = _replay_calibrator(range(100, 126))
    # Refuses to be scanned rather than counting the scans and asserting afterwards:
    # letting an unbounded scan run to completion to measure it is the failure.
    calibrator._replay_db = _ScanCapped(calibrator._replay_db, cap=100)
    assert calibrator.get_missing_replay_iterations(105, 10**9) == (
        10**9 - 105 + 1 - 21,
        [126, 127, 128, 129, 130, 131, 132, 133],
    )


def test_missing_replay_iterations_of_an_inverted_window() -> None:
    """An inverted window holds nothing and misses nothing, not a negative count.

    run.py rejects one before it reaches here, but a count below zero is not an
    answer to give a caller that asks directly.
    """
    calibrator = _replay_calibrator(range(100, 126))
    assert calibrator.get_missing_replay_iterations(125, 100) == (0, [])


def test_missing_replay_iterations_requires_replay_mode() -> None:
    with pytest.raises(ValueError, match="only valid in REPLAY mode"):
        Calibrator().get_missing_replay_iterations(0, 1)


def test_replay_token_count_when_every_layer_agrees() -> None:
    assert _replay_calibrator(range(100, 103), tokens=64).get_replay_token_count() == 64


def test_replay_token_count_sums_the_chunks_of_one_layer() -> None:
    """MoE chunking records one entry per (layer, chunk), not one per layer.

    maybe_collect_or_replay_slots() is called from _forward_chunk_impl(), which
    _forward_multiple_chunks() runs once per chunk, so one record holds a chunk's
    token count rather than the iteration's.
    """
    calibrator = _replay_calibrator([100], layers=1)
    calibrator._replay_db[100]["metadata"] = [
        {"layer_idx": 0, "num_slots": 256, "token_selected_slots_shape": [n, 6]}
        for n in (2048, 2048)
    ]
    assert calibrator.get_replay_token_count() == 4096


def test_replay_token_count_accepts_an_uneven_chunk_split() -> None:
    """split_chunk(4096, 3) is [1366, 1365, 1365]: three shapes, one iteration.

    Such a window is replayable, and narrowing it cannot help, because the shapes
    come from inside one iteration rather than from across the window.
    """
    calibrator = _replay_calibrator([100], layers=1)
    calibrator._replay_db[100]["metadata"] = [
        {"layer_idx": 0, "num_slots": 256, "token_selected_slots_shape": [n, 6]}
        for n in (1366, 1365, 1365)
    ]
    assert calibrator.get_replay_token_count() == 4096


def test_replay_token_count_rejects_layers_that_disagree() -> None:
    """Name the shapes and where they were recorded.

    A calibration whose layers disagree cannot be replayed under one CUDA graph,
    and the message belongs next to the data that explains it.
    """
    calibrator = _replay_calibrator(range(100, 103), tokens=64)
    calibrator._replay_db[101]["metadata"][0]["token_selected_slots_shape"] = [32, 6]
    with pytest.raises(ValueError, match=r"2 different routing shapes"):
        calibrator.get_replay_token_count()


def test_replay_token_count_compares_the_whole_shape() -> None:
    """Reject a range that agrees on tokens and differs in top_k.

    One CUDA graph holds one shape, and [64, 6] is not [64, 8]; comparing only the
    token dimension would call this range replayable.
    """
    calibrator = _replay_calibrator(range(100, 103), tokens=64, top_k=6)
    calibrator._replay_db[101]["metadata"][0]["token_selected_slots_shape"] = [64, 8]
    with pytest.raises(ValueError, match=r"different routing shapes"):
        calibrator.get_replay_token_count()


def test_replay_token_count_rejects_chunks_disagreeing_on_top_k() -> None:
    """Chunks of one layer are summed, so their trailing dims have to match.

    Summing [2048, 6] and [2048, 8] into "4096 tokens" would invent a shape that
    was never recorded.
    """
    calibrator = _replay_calibrator([100], layers=1)
    calibrator._replay_db[100]["metadata"] = [
        {"layer_idx": 0, "num_slots": 256, "token_selected_slots_shape": [2048, top_k]}
        for top_k in (6, 8)
    ]
    with pytest.raises(ValueError, match=r"disagree on the routing shape"):
        calibrator.get_replay_token_count()


def test_replay_token_count_is_scoped_to_the_window() -> None:
    """Ignore records outside the window being replayed.

    Unscoped, a single stray iteration at another shape makes the whole file look
    inconsistent and takes a perfectly replayable window down with it.
    """
    calibrator = _replay_calibrator(range(105, 126), tokens=64)
    calibrator._replay_db[99] = {
        "metadata": [
            {"layer_idx": k, "num_slots": 256, "token_selected_slots_shape": [32, 6]}
            for k in range(4)
        ]
    }
    with pytest.raises(ValueError, match=r"different routing shapes"):
        calibrator.get_replay_token_count()
    assert calibrator.get_replay_token_count(105, 125) == 64
    with pytest.raises(ValueError, match=r"different routing shapes"):
        calibrator.get_replay_token_count(99, 125)


def test_replay_token_count_rejects_an_empty_window() -> None:
    calibrator = _replay_calibrator(range(100, 126), tokens=64)
    with pytest.raises(ValueError, match=r"No routing recorded over"):
        calibrator.get_replay_token_count(200, 300)


def test_replay_token_count_requires_replay_mode() -> None:
    with pytest.raises(ValueError, match="only valid in REPLAY mode"):
        Calibrator().get_replay_token_count()


class _Layer:
    """Stands in for a decoder layer: the one thing the calibrator wraps."""

    def __init__(self) -> None:
        self.calls = 0

    def forward(self, *args, **kwargs) -> None:
        self.calls += 1
        return None


class _Holder:
    model: "_Holder"

    def __init__(self, **attrs) -> None:
        self.__dict__.update(attrs)


def test_decoder_layers_of_a_plain_causal_lm() -> None:
    layers = [_Layer(), _Layer()]
    assert _decoder_layers(_Holder(model=_Holder(layers=layers))) is layers


@pytest.mark.parametrize("attr", ["layers", "block", "blocks", "h"])
def test_decoder_layers_under_each_known_name(attr: str) -> None:
    layers = [_Layer()]
    assert _decoder_layers(_Holder(model=_Holder(**{attr: layers}))) is layers


def test_decoder_layers_accepts_a_module_list() -> None:
    """A PyTorch ModuleList remains a supported layer container."""
    layers = torch.nn.ModuleList([torch.nn.Identity()])
    assert _decoder_layers(_Holder(layers=layers)) is layers


def test_decoder_layers_of_a_vl_wrapper_without_an_inner_model() -> None:
    """A wrapper that holds its stack directly, with no inner `.model`."""
    layers = [_Layer(), _Layer(), _Layer()]
    assert _decoder_layers(_Holder(layers=layers)) is layers


def test_decoder_layers_descends_into_llm() -> None:
    """The bug this function exists for.

    Qwen3.5-9B registers as `Qwen3_5VLModel`, which keeps the causal LM under
    `llm` rather than `model`, so its stack is at `model.llm.model.layers`.
    Stopping after one unwrap raised NoDecoderLayers here, which is a better
    failure than the original AttributeError and is still a failure.
    """
    layers = [_Layer(), _Layer()]
    vl = _Holder(llm=_Holder(model=_Holder(layers=layers)))
    assert _decoder_layers(vl) is layers


def test_decoder_layers_descends_into_language_model() -> None:
    """The HF-style `*ForConditionalGeneration` shape, Gemma-3/4 among them."""
    layers = [_Layer()]
    assert _decoder_layers(_Holder(language_model=_Holder(model=_Holder(layers=layers)))) is layers


def test_decoder_layers_skips_unimplemented_language_model() -> None:
    class _VisionLanguageWrapper(_Holder):
        @property
        def language_model(self):
            raise NotImplementedError

    layers = [_Layer()]
    wrapper = _VisionLanguageWrapper(llm=_Holder(model=_Holder(layers=layers)))
    assert _decoder_layers(wrapper) is layers


@pytest.mark.parametrize("wrapper", ["llm", "language_model"])
def test_decoder_layers_searches_past_an_empty_model_branch(wrapper: str) -> None:
    """An empty higher-priority branch must not hide another decoder stack."""
    layers = [_Layer(), _Layer()]
    model = _Holder(model=_Holder(), **{wrapper: _Holder(layers=layers)})
    assert _decoder_layers(model) is layers


def test_decoder_layers_preserves_wrapper_priority() -> None:
    """Prefer the model subtree before trying sibling wrapper names."""
    preferred = [_Layer()]
    other = [_Layer()]
    model = _Holder(model=_Holder(model=_Holder(layers=preferred)), llm=_Holder(layers=other))
    assert _decoder_layers(model) is preferred


@pytest.mark.parametrize("unused_attr", ["llm", "language_model"])
def test_decoder_layers_does_not_read_unused_wrapper_properties(unused_attr: str) -> None:
    accessed = []

    def unavailable(self: object) -> None:
        accessed.append(unused_attr)
        raise NotImplementedError("Unused wrapper property was read")

    wrapper_type = type("Wrapper", (_Holder,), {unused_attr: property(unavailable)})
    layers = [_Layer()]
    model = wrapper_type(model=_Holder(model=_Holder(layers=layers)))
    calibrator = Calibrator()
    calibrator.mode = Mode.MARK
    assert calibrator.maybe_wrap_model(model) is model
    assert layers[0].forward() is None
    assert layers[0].calls == 1
    assert not accessed


def test_decoder_layers_searches_past_a_cyclic_model_branch() -> None:
    """A cycle in one wrapper branch must not hide another decoder stack."""
    layers = [_Layer()]
    model = _Holder(llm=_Holder(layers=layers))
    model.model = _Holder(model=model)
    assert _decoder_layers(model) is layers


def test_decoder_layers_stops_on_a_self_referential_wrapper() -> None:
    """A wrapper whose `model` is itself must not spin."""
    holder = _Holder()
    holder.model = holder
    with pytest.raises(NoDecoderLayers):
        _decoder_layers(holder)


def test_decoder_layers_skips_a_mapping_named_h() -> None:
    """A dict passes __getitem__ and len(), then raises KeyError on [0].

    `h` is the one name here that a config mapping plausibly collides with, and
    catching only TypeError let that one attribute abort the search before the
    real stack was found.
    """
    layers = [_Layer()]
    holder = _Holder(h={"attn": 1}, blocks=layers)
    assert _decoder_layers(_Holder(model=holder)) is layers


@pytest.mark.parametrize("mapping_type", [dict, UserDict])
def test_decoder_layers_skips_an_integer_keyed_mapping(
    mapping_type: type[dict] | type[UserDict],
) -> None:
    """An integer-keyed mapping must not hide a later layer-list candidate."""
    layers = [_Layer()]
    model = _Holder(layers=mapping_type({0: _Layer()}), blocks=layers)
    assert _decoder_layers(model) is layers


@pytest.mark.parametrize("mapping", [{"attn": 1}, {0: _Layer()}, UserDict({0: _Layer()})])
def test_decoder_layers_raises_when_only_a_mapping_is_present(mapping: Mapping) -> None:
    with pytest.raises(NoDecoderLayers):
        _decoder_layers(_Holder(model=_Holder(h=mapping)))


def _wrapped_chain(unwraps: int, layers) -> _Holder:
    """`layers` behind `unwraps` levels of `.model`."""
    obj = _Holder(layers=layers)
    for _ in range(unwraps):
        obj = _Holder(model=obj)
    return obj


@pytest.mark.parametrize("unwraps", [0, 1, 2, 3, 4])
def test_decoder_layers_searches_the_whole_budget(unwraps: int) -> None:
    """Examine the object reached by the last permitted unwrap.

    `range(_MAX_UNWRAP_DEPTH)` searched the root and three levels while the name
    promised four, so a four-deep layout raised instead of resolving.
    """
    layers = [_Layer()]
    assert _decoder_layers(_wrapped_chain(unwraps, layers)) is layers


def test_decoder_layers_retries_a_shared_branch_with_its_own_depth_budget() -> None:
    """A shorter sibling path can reach layers beyond the first path's budget."""
    layers = [_Layer()]
    shared = _wrapped_chain(3, layers)
    model = _Holder(model=_Holder(model=shared), llm=shared)
    assert _decoder_layers(model) is layers


def test_decoder_layers_stops_one_level_past_the_budget() -> None:
    """The budget is a bound, not a suggestion -- one level further refuses."""
    with pytest.raises(NoDecoderLayers):
        _decoder_layers(_wrapped_chain(5, [_Layer()]))


def test_maybe_wrap_model_wraps_layers_behind_a_nested_wrapper() -> None:
    """Through the public entry point, not the helper.

    _decoder_layers is what the tests above exercise, but what the calibrator
    actually does is assign onto `forward` for every layer it returns. A
    regression that left nested `llm` layers unwrapped would pass every test
    above and measure nothing at run time.

    MARK mode reaches _wrap_layer_forward without touching CUDA.
    """
    layers = [_Layer(), _Layer(), _Layer()]
    model = _Holder(llm=_Holder(model=_Holder(layers=layers)))
    originals = [layer.forward for layer in layers]

    calibrator = Calibrator()
    calibrator.mode = Mode.MARK
    assert calibrator.maybe_wrap_model(model) is model

    for idx, (layer, original) in enumerate(zip(layers, originals)):
        assert layer.forward is not original, f"layer {idx} left unwrapped"
        # `==`, not `is`: attribute access builds a fresh bound method each time,
        # so the object captured before wrapping is never identical to the one
        # functools.wraps recorded, however correct the wrapping is.
        assert unwrap(layer.forward) == original
        # The wrapper has to delegate, not replace.
        assert layer.forward() is None
        assert layer.calls == 1


def test_decoder_layers_rejects_a_decoy_container() -> None:
    """A sized, indexable attribute is not by itself a decoder stack.

    `_wrap_layer_forward` assigns `forward` onto each item it is handed, so
    accepting a list of, say, config dicts would wrap nothing, measure nothing,
    and still produce a number.
    """
    with pytest.raises(NoDecoderLayers, match="none of"):
        _decoder_layers(_Holder(model=_Holder(blocks=[{"hidden": 4096}])))


def test_decoder_layers_skips_an_empty_candidate_for_a_real_one() -> None:
    """An architecture may define the name and leave it empty."""
    layers = [_Layer()]
    assert _decoder_layers(_Holder(model=_Holder(layers=[], blocks=layers))) is layers


def test_decoder_layers_skips_a_candidate_that_rejects_integer_indexing() -> None:
    class _NonIndexableLayers:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int):
            raise TypeError("integer indexing is unavailable")

    layers = [_Layer()]
    wrapper = _Holder(layers=_NonIndexableLayers(), blocks=layers)
    assert _decoder_layers(wrapper) is layers


def test_decoder_layers_names_the_type_it_could_not_resolve() -> None:
    """The message has to say which class to go read, not just that it failed."""
    with pytest.raises(NoDecoderLayers, match=r"_Holder keeps its decoder layers"):
        _decoder_layers(_Holder(model=_Holder(decoder=[_Layer()])))
