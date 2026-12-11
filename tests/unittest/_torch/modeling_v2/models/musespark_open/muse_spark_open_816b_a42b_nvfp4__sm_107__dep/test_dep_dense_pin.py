# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_dense_gemm_pin`` (the DEP target's ``dense_pin.py``) on the host, and on an sm107 device.

Host: ``dense_pin.py`` is loaded from its file with ``_tep`` and the logger stubbed. The tests
pin the table (sites, row counts above the low-M band, split-K 1 only), the modules a layer
offers per site, the install (re-class in front of each projection's class, once), the mixin's
choice (a call the pins take runs the pins; any other call runs the class behind it with its
arguments) and the import seam (``TEP_MODULES`` only).

Device (sm107 only, skipped elsewhere): the real ``DensePins`` built from ``PINS`` proves every
pinned product bitwise ``F.linear``'s (``prove_bitwise``), the pinned calls replay inside a CUDA
graph with the same bits, and ``takes`` refuses the calls the module docstring excludes.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[7]
_FAMILY = _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
_DEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__dep"
_TEP_DIR = _FAMILY / "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_ALIAS = "_musespark_open_dep_dense_pin_under_test"


class _Log:
    def __init__(self) -> None:
        self.lines = []

    def info(self, message, *args, **kwargs) -> None:
        self.lines.append(str(message))


_LOG = _Log()


def _load():
    package = types.ModuleType(_ALIAS)
    package.__path__ = [str(_DEP_DIR)]
    tep = types.ModuleType(f"{_ALIAS}._tep")
    tep.TEP_PACKAGE = "_musespark_open_tep_stub_for_dense_pin"
    logger = types.ModuleType("tensorrt_llm.logger")
    logger.logger = _LOG
    saved = {name: sys.modules.get(name) for name in ("tensorrt_llm.logger",)}
    sys.modules[_ALIAS] = package
    sys.modules[f"{_ALIAS}._tep"] = tep
    sys.modules["tensorrt_llm.logger"] = logger
    try:
        return importlib.import_module(f"{_ALIAS}.dense_pin")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


DP = _load()


# --------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------
def test_the_table_is_well_formed():
    assert DP.check_table() == []
    assert DP.PINS, "the table pins nothing"
    for site, cells in DP.PINS.items():
        assert site in DP.SITES
        for rows, config in cells:
            assert len(config) == len(DP.CONFIG_FIELDS)
            assert config[DP.CONFIG_FIELDS.index("splitk")] == 1
            assert all(row > DP.LOW_M_ROWS and row % DP.ROW_STEP == 0 for row in rows)


@pytest.mark.parametrize(
    "pins, problem",
    [
        ({"lm_head": ()}, "unknown site"),
        ({"pool": (((24,), (66,) * 9),)}, "not a multiple of 8 above 32"),
        ({"pool": (((132,), (66,) * 9),)}, "not a multiple of 8 above 32"),
        ({"pool": (((136, 136), (66, 1, 1, 0, 0, 0, 35, 0, 6)),)}, "pinned twice"),
        ({"pool": (((136,), (66, 1, 4, 0, 0, 0, 35, 0, 6)),)}, "not split-K 1"),
        ({"pool": (((136,), (66, 1, 1)),)}, "has not 9 fields"),
    ],
)
def test_a_bad_table_is_named(pins, problem):
    problems = DP.check_table(pins)
    assert any(problem in item for item in problems), problems


def test_pinned_rows_and_describe():
    pins = {"unpool": (((200, 208), (66,) + (1,) * 8),), "qkv": (((104,), (66,) + (1,) * 8),)}
    assert DP.pinned_rows("unpool", pins) == {200, 208}
    assert DP.pinned_rows("o_proj", pins) == frozenset()
    assert DP.describe(pins) == "unpool at 2 row counts (200..208); qkv at 1 row counts (104..104)"
    assert DP.describe({}) == "nothing pinned"


def test_the_sites_are_the_four_replicated_bf16_projections():
    assert {site: shape for site, (shape, _) in DP.SITES.items()} == {
        "qkv": (18432, 8192),
        "o_proj": (8192, 8192),
        "pool": (4096, 8192),
        "unpool": (8192, 4096),
    }
    assert len({shape for shape, _ in DP.SITES.values()}) == len(DP.SITES)


# --------------------------------------------------------------------------
# The modules and the install
# --------------------------------------------------------------------------
class _Linear(torch.nn.Module):
    """A stand-in projection: ``apply_linear`` records its call and returns a marker."""

    def __init__(self, n, k):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(n, k, device="meta"), requires_grad=False)
        self.calls = []

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        self.calls.append((input, bias, lora_params, layer_idx))
        return "built-in"


def _model(layers=3, broken=None):
    out = []
    for index in range(layers):
        attn = types.SimpleNamespace(qkv_proj=_Linear(18432, 8192), o_proj=_Linear(8192, 8192))
        ff = types.SimpleNamespace(pooler=_Linear(4096, 8192), unpooler=_Linear(8192, 4096))
        if broken == index:
            ff.pooler = _Linear(4096, 4096)
        out.append(types.SimpleNamespace(layer_idx=index, self_attn=attn, feed_forward=ff))
    return types.SimpleNamespace(layers=out)


def test_site_modules_reads_every_layer_in_order():
    model = _model()
    found = DP.site_modules(model)
    assert [m is layer.self_attn.qkv_proj for m, layer in zip(found["qkv"], model.layers)] == [
        True
    ] * 3
    assert [len(found[site]) for site in DP.SITES] == [3, 3, 3, 3]


def test_a_layer_without_a_pinnable_projection_is_refused():
    with pytest.raises(ValueError, match="layer 1 pool"):
        DP.site_modules(_model(broken=1))


class _Pins:
    """A stand-in ``DensePins``: takes the rows of ``rows`` for the shapes of ``shape_rows``."""

    def __init__(self, shape_rows):
        self.shape_rows = shape_rows
        self.calls = []
        self.lines = 0

    def shapes(self):
        return {shape: frozenset(rows) for shape, rows in self.shape_rows.items()}

    def takes(self, module, hidden_states, bias, lora_params):
        rows = self.shape_rows.get(tuple(module.weight.shape), ())
        return bias is None and not lora_params and hidden_states.shape[0] in rows

    def report(self, shape, rows):
        self.lines += 1
        return f"pinned {shape} {rows}" if self.lines == 1 else None

    def __call__(self, hidden_states, weight):
        self.calls.append((hidden_states.shape[0], tuple(weight.shape)))
        return "pinned"


def test_install_reclasses_every_site_once_unarmed_and_keeps_the_class_behind():
    model = _model()
    counts = DP.install(model)
    assert counts == {"qkv": 3, "o_proj": 3, "pool": 3, "unpool": 3}
    layer = model.layers[0]
    for module in (layer.self_attn.qkv_proj, layer.feed_forward.unpooler):
        assert isinstance(module, DP.PinnedDenseLinear)
        assert isinstance(module, _Linear)
        assert module._dep_dense_pins is None
    cls = type(layer.feed_forward.unpooler)
    DP.install(model)
    assert type(layer.feed_forward.unpooler) is cls
    assert type(model.layers[2].self_attn.qkv_proj) is type(layer.self_attn.qkv_proj)
    x = torch.empty(200, 4096, device="meta")
    assert layer.feed_forward.unpooler.apply_linear(x, None) == "built-in"


def test_arm_hands_the_pins_to_the_pinned_shapes_only():
    model = _model()
    DP.install(model)
    pins = _Pins({(8192, 4096): (200,), (18432, 8192): (104,)})
    assert DP.arm(model, pins) == {"qkv": 3, "unpool": 3}
    layer = model.layers[1]
    assert layer.feed_forward.unpooler._dep_dense_pins is pins
    assert layer.self_attn.qkv_proj._dep_dense_pins is pins
    assert layer.self_attn.o_proj._dep_dense_pins is None
    assert layer.feed_forward.pooler._dep_dense_pins is None


def test_arm_before_install_is_refused():
    with pytest.raises(ValueError, match="not installed before arming"):
        DP.arm(_model(1), _Pins({(8192, 4096): (200,)}))


def test_the_mixin_runs_the_pins_only_for_a_call_they_take():
    model = _model(1)
    pins = _Pins({(8192, 4096): (200,)})
    DP.install(model)
    DP.arm(model, pins)
    unpool = model.layers[0].feed_forward.unpooler
    x = torch.empty(200, 4096, device="meta")
    assert unpool.apply_linear(x, None) == "pinned"
    assert pins.calls == [(200, (8192, 4096))]
    assert unpool.calls == []
    assert any("pinned (8192, 4096) 200" in line for line in _LOG.lines)
    other = torch.empty(192, 4096, device="meta")
    assert unpool.apply_linear(other, None, {"lora": 1}, 7) == "built-in"
    assert unpool.calls == [(other, None, {"lora": 1}, 7)]
    bias = torch.empty(8192, device="meta")
    assert unpool.apply_linear(x, bias) == "built-in"
    assert len(pins.calls) == 1


def test_an_installed_module_without_pins_is_the_class_behind():
    model = _model(1)
    DP.install(model)
    DP.arm(model, _Pins({(8192, 4096): (200,)}))
    unpool = model.layers[0].feed_forward.unpooler
    unpool._dep_dense_pins = None
    assert unpool.apply_linear(torch.empty(200, 4096, device="meta"), None) == "built-in"


# --------------------------------------------------------------------------
# The import seam
# --------------------------------------------------------------------------
def test_the_module_reads_the_tep_modules_it_declares_only():
    text = (_DEP_DIR / "dense_pin.py").read_text()
    for name in DP.TEP_MODULES:
        assert f'tep("{name}")' in text, name
        assert (_TEP_DIR / (name.replace(".", "/") + ".py")).exists(), name
    with pytest.raises(KeyError):
        DP.tep("dispatch")


# --------------------------------------------------------------------------
# On an sm107 device
# --------------------------------------------------------------------------
def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


_DEVICE = pytest.mark.skipif(not _sm107(), reason="needs an sm_107 device")


def _real_pins():
    """``dense_pin.py`` imported under its package (the real TEP bindings), and its pins."""
    module = importlib.import_module(
        "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
        "muse_spark_open_816b_a42b_nvfp4__sm_107__dep.dense_pin"
    )
    return module, module.DensePins()


@_DEVICE
def test_every_pinned_product_is_bitwise_f_linear_on_the_device():
    module, pins = _real_pins()
    assert pins.prove_bitwise(seed=0) == []
    assert pins.prove_bitwise(seed=1) == []
    assert {shape: set(rows) for shape, rows in pins.shapes().items()} == {
        module.SITES[site][0]: set(module.pinned_rows(site)) for site in module.PINS
    }


@_DEVICE
def test_the_pinned_calls_replay_in_a_cuda_graph_with_the_same_bits():
    module, pins = _real_pins()
    torch.manual_seed(3)
    for (n, k), rows in sorted(pins.shapes().items()):
        weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        for m in sorted(rows):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            want = torch.nn.functional.linear(x, weight)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                pins(x, weight)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = pins(x, weight)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, want), (n, k, m)
            x.copy_(torch.randn_like(x))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, torch.nn.functional.linear(x, weight)), (n, k, m)


@_DEVICE
def test_takes_refuses_what_it_must():
    module, pins = _real_pins()
    (n, k), rows = sorted(pins.shapes().items())[0]
    m = min(rows)
    linear = types.SimpleNamespace(
        weight=torch.zeros(n, k, device="cuda", dtype=torch.bfloat16), lora=None
    )
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    assert pins.takes(linear, x, None, None)
    assert not pins.takes(linear, x, torch.zeros(n, device="cuda", dtype=torch.bfloat16), None)
    assert not pins.takes(linear, x, None, {"lora": 1})
    assert not pins.takes(linear, x[: m - 8] if m - 8 not in rows else x[:1], None, None)
    assert not pins.takes(linear, x.float(), None, None)
    assert not pins.takes(linear, x.cpu(), None, None)
    assert not pins.takes(
        linear, torch.zeros(k, m, device="cuda", dtype=torch.bfloat16).t(), None, None
    )
    cute = types.SimpleNamespace(weight=linear.weight, lora=None, use_cute_dsl_bf16_gemm=True)
    assert not pins.takes(cute, x, None, None)
    other = types.SimpleNamespace(
        weight=torch.zeros(n, k + 64, device="cuda", dtype=torch.bfloat16), lora=None
    )
    assert not pins.takes(
        other, torch.zeros(m, k + 64, device="cuda", dtype=torch.bfloat16), None, None
    )
