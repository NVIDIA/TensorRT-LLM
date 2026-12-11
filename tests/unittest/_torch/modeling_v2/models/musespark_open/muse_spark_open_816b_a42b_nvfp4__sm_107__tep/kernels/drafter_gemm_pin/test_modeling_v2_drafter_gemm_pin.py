# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the opt-in drafter GEMM pins (``drafter_gemm_pin``).

Host: the pinned row set of the ``ROWS`` ranges, the pin table's shape (drafter shapes, served
row counts, split-K-1 configurations), and the drafter GEMM methods: with no pins attached they
are the built-in path, with pins attached a call the pins take returns the pinned product and
every other call keeps the method's own path. GPU (sm_107): every pinned (shape, row count)
writes the built-in ``F.linear``'s bits, eagerly and replayed from a CUDA graph, on several
input / weight distributions; ``install`` attaches one set of pins to every site of a drafter.
"""

import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep import (  # noqa: E501
    spec_worker,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.drafter_gemm_pin import (  # noqa: E501
    pin as pin_path,
)

ON_SM107 = torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) == (10, 7)
needs_sm107 = pytest.mark.skipif(not ON_SM107, reason="the pins are validated on sm_107 only")

DEV = "cuda"
ENTRIES = sorted((shape, rows) for shape, by_rows in pin_path.PIN_TABLE.items() for rows in by_rows)


@pytest.fixture(autouse=True)
def _inference_mode():
    # The executor runs the model forward under inference mode; the pins take only no-grad calls.
    with torch.inference_mode():
        yield


# ------------------------------------------------------------------------------------------ host
def test_pinned_rows_are_the_multiples_of_8_in_the_ranges():
    assert pin_path.pinned_rows(((520, 536),)) == frozenset({520, 528, 536})
    assert pin_path.pinned_rows(((584, 600), (761, 768))) == frozenset({584, 592, 600, 768})
    with pytest.raises(ValueError, match="520..768"):
        pin_path.pinned_rows(((512, 768),))
    with pytest.raises(ValueError, match="no multiple of 8"):
        pin_path.pinned_rows(((745, 751),))


def test_the_pin_table_covers_drafter_shapes_at_served_rows_on_split_k_1():
    assert pin_path.PIN_TABLE, "the table pins nothing"
    shapes = set(pin_path.SITES.values()) | {pin_path.HEAD}
    served = range(pin_path.MIN_ROWS, pin_path.MAX_ROWS + 1, 8)
    for shape, by_rows in pin_path.PIN_TABLE.items():
        assert shape in shapes, shape
        assert by_rows, shape
        for rows, config in by_rows.items():
            assert rows in pin_path.shape_rows(shape, served), (shape, rows)
            config = dict(config)
            # The bitwise premise: one K pass, no reduction scheme, the nvjet algorithm.
            assert config["splitk"] == 1 and config["red"] == 0 and config["id"] == 66, (
                shape,
                rows,
            )


def test_the_draft_head_runs_7_rows_per_request():
    assert pin_path.shape_rows(pin_path.HEAD, {520, 528, 768}) == frozenset({455, 462, 672})
    assert pin_path.shape_rows((7168, 8192), {520, 768}) == frozenset({520, 768})
    table = {pin_path.HEAD: {455: pin_path._cfg(31, 0, 5), 574: pin_path._cfg(421, 3, 5)}}
    assert pin_path.table_for({520}, table) == {pin_path.HEAD: {455: pin_path._cfg(31, 0, 5)}}
    assert pin_path.table_for({528, 768}, table) == {}


def test_table_for_keeps_only_the_chosen_rows():
    table = {(8192, 2048): {520: pin_path._cfg(1, 0, 5), 600: pin_path._cfg(2, 0, 5)}}
    assert pin_path.table_for({600, 768}, table) == {(8192, 2048): {600: pin_path._cfg(2, 0, 5)}}
    assert pin_path.table_for({768}, table) == {}


class _FakePins:
    """Takes [rows, k] x [n, k] calls of ``rows`` rows and returns a marked product."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def run(self, x, weight):
        if x.shape[0] not in self.rows:
            return None
        self.calls += 1
        return F.linear(x, weight) + 1000.0


def _linear(in_features, out_features):
    from tensorrt_llm._torch.modules.linear import Linear

    linear = Linear(in_features, out_features, bias=False, dtype=torch.float32)
    linear.weight.data = torch.randn(out_features, in_features) * 0.1
    linear.quant_method = spec_worker.FixedTacticLinearMethod(False, {})
    return linear


def test_the_linear_method_without_pins_is_the_built_in_path():
    linear = _linear(16, 8)
    assert linear.quant_method._drafter_gemm_pins is None
    x = torch.randn(24, 16)
    torch.testing.assert_close(linear(x), F.linear(x, linear.weight), rtol=0, atol=0)


def test_the_linear_method_runs_the_pins_only_for_the_calls_they_take():
    linear = _linear(16, 8)
    pins = _FakePins({24})
    linear.quant_method._drafter_gemm_pins = pins
    x = torch.randn(24, 16)
    torch.testing.assert_close(linear(x), F.linear(x, linear.weight) + 1000.0, rtol=0, atol=0)
    # A 3-D input of the same rows is flattened as the built-in GEMM flattens it.
    torch.testing.assert_close(
        linear(x.view(3, 8, 16)), (F.linear(x, linear.weight) + 1000.0).view(3, 8, 8)
    )
    y = torch.randn(16, 16)
    torch.testing.assert_close(linear(y), F.linear(y, linear.weight), rtol=0, atol=0)
    assert pins.calls == 2


def test_the_linear_method_keeps_the_cute_dsl_gemm_of_a_module_on_it(monkeypatch):
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod

    linear = _linear(16, 8)
    pins = _FakePins({24})
    linear.quant_method._drafter_gemm_pins = pins
    linear.use_cute_dsl_bf16_gemm = True
    built_in = []

    def _built_in_apply(self, module, input, bias):
        built_in.append(input.shape[0])
        return F.linear(input, module.weight)

    monkeypatch.setattr(UnquantizedLinearMethod, "apply", _built_in_apply)
    x = torch.randn(24, 16)
    out = linear.quant_method.apply(linear, x, None)
    torch.testing.assert_close(out, F.linear(x, linear.weight), rtol=0, atol=0)
    assert pins.calls == 0 and built_in == [24]


def test_the_convolution_projection_runs_the_pins_only_for_the_calls_they_take():
    proj = nn.Linear(16, 8, bias=False)
    proj.__class__ = spec_worker.FixedTacticProjection
    proj._fixed_gemm_pdl = False
    proj._fixed_gemm_tactics = {}
    x = torch.randn(24, 16)
    with torch.no_grad():
        torch.testing.assert_close(proj(x), F.linear(x, proj.weight), rtol=0, atol=0)
        proj._drafter_gemm_pins = _FakePins({24})
        torch.testing.assert_close(proj(x), F.linear(x, proj.weight) + 1000.0, rtol=0, atol=0)
        y = torch.randn(16, 16)
        torch.testing.assert_close(proj(y), F.linear(y, proj.weight), rtol=0, atol=0)


def test_the_draft_head_processor_runs_the_pins_only_on_its_checked_head():
    from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.draft_head import (  # noqa: E501
        head as head_path,
    )

    class _Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8, 16), requires_grad=False)
            self.bias = None
            self.tp_mode = None

        def apply_linear(self, x, bias):
            return F.linear(x, self.weight)

    lm_head = _Head()
    processor = head_path.ShardDraftLogitsProcessor(nn.Identity())
    x = torch.randn(14, 16)
    gathers = head_path.gathers_column_shards
    head_path.gathers_column_shards = lambda head: True
    try:
        torch.testing.assert_close(processor(x, lm_head, None, True), F.linear(x, lm_head.weight))
        pins = _FakePins({14})
        processor.__dict__["_drafter_gemm_pins"] = pins
        # Not the head the install checked: the head's own GEMM.
        torch.testing.assert_close(processor(x, lm_head, None, True), F.linear(x, lm_head.weight))
        processor.__dict__["_drafter_gemm_pin_head"] = lm_head
        torch.testing.assert_close(
            processor(x, lm_head, None, True), F.linear(x, lm_head.weight) + 1000.0
        )
        y = torch.randn(7, 16)
        torch.testing.assert_close(processor(y, lm_head, None, True), F.linear(y, lm_head.weight))
        assert pins.calls == 1
        assert "_drafter_gemm_pins" not in dict(processor.named_modules())
    finally:
        head_path.gathers_column_shards = gathers


def test_install_refuses_a_model_that_is_not_a_dflash_drafter():
    with pytest.raises(ValueError, match="not a DFlashForCausalLM"):
        pin_path.install(nn.Linear(2, 2), ((520, 768),))
    with pytest.raises(ValueError, match="not a DFlashForCausalLM"):
        pin_path.install(None, ((520, 768),))


# ------------------------------------------------------------------------------------------ GPU
def _inputs(k: int, n: int, rows: int, seed: int, kind: str):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = torch.randn(n, k, generator=g, device=DEV) * 0.02
    w[seed % 7 :: 509] *= 8.0
    x = torch.randn(rows, k, generator=g, device=DEV)
    if kind == "heavy":
        # Heavy tails, a few massive channels and the last 8 rows zero (graph padding rows).
        x = x * torch.exp2(torch.randint(-6, 7, x.shape, generator=g, device=DEV).float())
        x[:, :6] *= 80.0
        x[-8:] = 0.0
    elif kind == "large":
        x = x * 64.0
    return x.to(torch.bfloat16).contiguous(), w.to(torch.bfloat16).contiguous()


@pytest.fixture(scope="module")
def pins():
    return pin_path.DrafterGemmPins(range(pin_path.MIN_ROWS, pin_path.MAX_ROWS + 1, 8))


@needs_sm107
@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: f"{e[0][1]}x{e[0][0]}-{e[1]}")
@pytest.mark.parametrize("kind", ("normal", "heavy", "large"))
def test_every_pin_writes_the_bits_of_f_linear(pins, entry, kind):
    (k, n), rows = entry
    for seed in range(2):
        x, w = _inputs(k, n, rows, seed + 31 * rows + n, kind)
        want = F.linear(x, w)
        got = pins.run(x, w)
        torch.cuda.synchronize()
        assert got is not None, entry
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (entry, kind, seed)


@needs_sm107
def test_the_pins_replay_from_a_cuda_graph(pins):
    inputs = [_inputs(k, n, rows, 7 + rows, "heavy") for (k, n), rows in ENTRIES[::5]]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for x, w in inputs:
            pins.run(x, w)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [pins.run(x, w) for x, w in inputs]
    for x, _ in inputs:  # new values in the captured buffers
        x.copy_(torch.randn_like(x, dtype=torch.float32).to(torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    for (x, w), out in zip(inputs, outs):
        assert torch.equal(out.view(torch.int16), F.linear(x, w).view(torch.int16))


@needs_sm107
def test_the_pins_decline_what_they_do_not_pin(pins):
    (k, n), rows = ENTRIES[0]
    x, w = _inputs(k, n, rows, 3, "normal")
    assert pins.run(x[:-1], w) is None  # not a pinned row count (and not a multiple of 8)
    assert pins.run(x.float(), w) is None
    wide = torch.zeros(rows, 2 * k, device=DEV, dtype=torch.bfloat16)
    assert pins.run(wide[:, :k], w) is None  # non-contiguous input
    assert pins.run(x, w[:, : k // 2].contiguous()) is None  # shape mismatch
    with torch.inference_mode(False):
        assert torch.is_grad_enabled()
        assert pins.run(x.clone(), w.clone()) is None  # a call with grad enabled
    other = torch.zeros(24, 40, device=DEV, dtype=torch.bfloat16)
    assert pins.run(torch.zeros(rows, 40, device=DEV, dtype=torch.bfloat16), other) is None


@needs_sm107
def test_install_attaches_one_set_of_pins_to_every_drafter_site(monkeypatch):
    from tensorrt_llm._torch.models import modeling_dflash

    holders = [types.SimpleNamespace() for _ in range(4)]

    class _Drafter(modeling_dflash.DFlashForCausalLM):
        def __init__(self):  # no model build: the sites come from the patched lookup
            nn.Module.__init__(self)

    monkeypatch.setattr(
        pin_path, "_sites", lambda model: ([(str(i), h) for i, h in enumerate(holders)], [])
    )
    drafter = _Drafter()
    first = pin_path.install(drafter, ((584, 640),))
    assert all(h._drafter_gemm_pins is first for h in holders)
    chosen = pin_path.pinned_rows(((584, 640),))
    assert all(
        r in pin_path.shape_rows(shape, chosen) for shape, s in first.shapes.items() for r in s.rows
    )
    # The draft head's 7-row calls of the same steps are pinned too.
    assert pin_path.HEAD in first.shapes and min(first.shapes[pin_path.HEAD].rows) == 511
    # A repeated install with the same rows keeps the same pins.
    assert pin_path.install(drafter, ((584, 640),)) is first
    monkeypatch.setattr(
        pin_path, "_sites", lambda model: ([("0", holders[0])], ["model.layers.0.mlp.down_proj x"])
    )
    with pytest.raises(ValueError, match="cannot run here"):
        pin_path.install(drafter, ((584, 640),))
