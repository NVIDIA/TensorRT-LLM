# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the opt-in data-free FP4 MLA global scales (TRTLLM_FP4_MLA_DATA_FREE_SCALES).

The FP4 MLA package reads the switch once, at import, so each test loads a private copy of
``attention_backend/fp4_mla/__init__.py`` under the environment value it needs. The compiled
``tensorrt_llm`` modules that the package imports are replaced by small stand-ins
(``get_env_flag`` is taken verbatim from ``tensorrt_llm/_utils.py``); torch and triton are imported
for real. The kernel modules, the KV cache manager and the attention metadata are checked from
their source. The numerics tests are pure torch models of the NVFP4 cache writer and of the CuTe
DSL decode scale algebra. No GPU is used. ``python test_fp4_mla_data_free_scales.py`` prints the
relative-error tables.
"""

import ast
import importlib.util
import itertools
import math
import os
import pathlib
import sys
import types
import typing

import pytest
import torch

pytest.importorskip("triton")

pytestmark = pytest.mark.cpu_only

_ROOT = pathlib.Path(__file__).resolve().parents[4]
_PKG = _ROOT / "tensorrt_llm/_torch/attention_backend/fp4_mla"
_KERNEL_MODULES = (
    _PKG / "fp4_mla_cutedsl_mufu16.py",
    _PKG / "fp4_mla_cutedsl_mufu16_fused_v_transpose.py",
)
_ENV = "TRTLLM_FP4_MLA_DATA_FREE_SCALES"
_STUBBED = ("tensorrt_llm", "tensorrt_llm._utils", "tensorrt_llm.bindings", "tensorrt_llm.logger")
_load_count = itertools.count()

E4M3_MAX = 448.0
E4M3_MIN_NORMAL = 2.0**-6
FP4_MAX = 6.0
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
G_STATIC_KV = 448.0 * 6.0 / 30.0
G_STATIC_Q = 448.0 * 6.0 / 400.0


def _product_get_env_flag():
    """``tensorrt_llm._utils.get_env_flag`` compiled from its source, without the compiled package."""
    tree = ast.parse((_ROOT / "tensorrt_llm/_utils.py").read_text())
    keep = {"_ENV_FLAG_TRUE_VALUES", "_ENV_FLAG_FALSE_VALUES", "get_env_flag"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in keep for target in node.targets
        ):
            body.append(node)
    namespace = {"os": os, "Optional": typing.Optional}
    exec(compile(ast.Module(body=body, type_ignores=[]), "_utils.py", "exec"), namespace)
    return namespace["get_env_flag"]


class _RecordingLogger:
    def __init__(self):
        self.lines = []

    def _record(self, *msg, **_):
        self.lines.append(" ".join(map(str, msg)))

    info = warning = warning_once = debug = error = _record


def _load_fp4_mla(env_value=None):
    """Load a private copy of the FP4 MLA package with ``TRTLLM_FP4_MLA_DATA_FREE_SCALES=env_value``.

    ``None`` leaves the variable unset. Returns the module; its ``logger`` records the log lines.
    """
    utils = types.ModuleType("tensorrt_llm._utils")
    utils.get_env_flag = _product_get_env_flag()
    utils.get_sm_version = lambda: 107
    utils.prefer_pinned = lambda: True
    utils.mpi_allgather = lambda obj: obj  # as without multi-device MPI
    bindings = types.ModuleType("tensorrt_llm.bindings")
    bindings.DataType = types.SimpleNamespace(NVFP4="NVFP4", FP8="FP8")
    logger_module = types.ModuleType("tensorrt_llm.logger")
    logger_module.logger = _RecordingLogger()
    package = types.ModuleType("tensorrt_llm")
    package.__path__ = []
    stubs = dict(zip(_STUBBED, (package, utils, bindings, logger_module)))

    name = f"_fp4_mla_data_free_under_test_{next(_load_count)}"
    spec = importlib.util.spec_from_file_location(
        name, _PKG / "__init__.py", submodule_search_locations=[str(_PKG)]
    )
    module = importlib.util.module_from_spec(spec)
    saved = {key: sys.modules.get(key) for key in _STUBBED}
    old_env = os.environ.get(_ENV)
    try:
        sys.modules.update(stubs)
        sys.modules[name] = module
        if env_value is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = env_value
        spec.loader.exec_module(module)
        return module
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
            del sys.modules[key]
        if old_env is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = old_env


def _global_scales(pkg):
    """(Q, KV, P) global scales of a loaded package."""
    return pkg.FP4_MLA_Q_GLOBAL_SCALE, pkg.FP4_MLA_KV_GLOBAL_SCALE, pkg.FP4_MLA_P_GLOBAL_SCALE


@pytest.fixture(scope="module")
def static_pkg():
    return _load_fp4_mla(None)


@pytest.fixture(scope="module")
def data_free_pkg():
    return _load_fp4_mla("1")


# --------------------------------------------------------------------------------------------------
# Mode selection
# --------------------------------------------------------------------------------------------------
def test_static_mode_keeps_the_published_constants(static_pkg):
    """Unset: exactly the static global scales the package always exported."""
    assert static_pkg.FP4_MLA_DATA_FREE_SCALES is False
    assert static_pkg.FP4_MLA_P_GLOBAL_SCALE == 448.0 * 6.0
    assert static_pkg.FP4_MLA_Q_GLOBAL_SCALE == 448.0 * 6.0 / 400.0
    assert static_pkg.FP4_MLA_KV_GLOBAL_SCALE == 448.0 * 6.0 / 30.0
    assert static_pkg.FP4_MLA_Q_STATIC_AMAX == 400.0
    assert static_pkg.FP4_MLA_KV_STATIC_AMAX == 30.0


@pytest.mark.parametrize("value", ["0", "", "  ", "false", "No", "off"])
def test_falsy_env_values_keep_the_static_mode(value):
    pkg = _load_fp4_mla(value)
    assert pkg.FP4_MLA_DATA_FREE_SCALES is False
    assert _global_scales(pkg) == (6.72, 89.6, 2688.0)


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_truthy_env_values_select_the_data_free_mode(value):
    pkg = _load_fp4_mla(value)
    assert pkg.FP4_MLA_DATA_FREE_SCALES is True
    assert _global_scales(pkg) == (1.0, 1.0, 1344.0)


@pytest.mark.parametrize("value", ["2", "data_free", "enable"])
def test_unknown_env_value_is_rejected(value):
    with pytest.raises(ValueError, match=_ENV):
        _load_fp4_mla(value)


def test_data_free_p_global_scale_comes_from_the_formats(static_pkg, data_free_pkg):
    """P = E4M3 max * E2M1 max / 2 ** headroom: 448 * 6 / 2 ** 1, the same constant in both modes."""
    for pkg in (static_pkg, data_free_pkg):
        assert pkg.FP4_MLA_P_ANCHOR_HEADROOM_LOG2 == 1.0
        assert pkg.FP4_MLA_DATA_FREE_P_GLOBAL_SCALE == 448.0 * 6.0 / 2.0**1 == 1344.0


def test_data_free_pv_block_scale_never_saturates_within_the_headroom(data_free_pkg):
    """(p_block_max / 6) * P / kv_global_scale stays <= 448 for every p <= 2 ** headroom."""
    pkg = data_free_pkg
    p_max = 2.0**pkg.FP4_MLA_P_ANCHOR_HEADROOM_LOG2
    assert p_max / 6.0 * pkg.FP4_MLA_P_GLOBAL_SCALE / pkg.FP4_MLA_KV_GLOBAL_SCALE <= 448.0
    # The static P (448 * 6) at kv_global_scale 1 would clamp every block with p in (1, 2].
    assert p_max / 6.0 * 448.0 * 6.0 > 448.0


@pytest.mark.parametrize("threshold, ok", [(0.0, True), (1.0, True), (1.5, False), (4.0, False)])
def test_anchor_threshold_guard(static_pkg, data_free_pkg, threshold, ok):
    if ok:
        data_free_pkg.check_fp4_mla_p_anchor_headroom(threshold)
    else:
        with pytest.raises(ValueError, match="headroom"):
            data_free_pkg.check_fp4_mla_p_anchor_headroom(threshold)
    static_pkg.check_fp4_mla_p_anchor_headroom(threshold)  # the static mode does not check


# --------------------------------------------------------------------------------------------------
# Wiring, checked from the source: every data-free path sits behind the switch
# --------------------------------------------------------------------------------------------------
def _module_tree(path):
    return ast.parse(path.read_text())


def _is_switch_test(node):
    return isinstance(node, ast.If) and (
        isinstance(node.test, ast.Name) and node.test.id == "FP4_MLA_DATA_FREE_SCALES"
    )


def _assignments_to(tree, name):
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]


def _parents(tree):
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _guarded_by_switch(node, parents):
    while node in parents:
        node = parents[node]
        if _is_switch_test(node):
            return True
    return False


@pytest.mark.parametrize("path", _KERNEL_MODULES, ids=lambda p: p.name)
def test_kernel_modules_switch_the_p_global_scale_only_behind_the_switch(path):
    tree = _module_tree(path)
    parents = _parents(tree)
    assignments = _assignments_to(tree, "FP4_MLA_P_GLOBAL_SCALE")
    static = [node for node in assignments if not _guarded_by_switch(node, parents)]
    switched = [node for node in assignments if _guarded_by_switch(node, parents)]
    # The published constant stays as it was ...
    assert [ast.unparse(node.value) for node in static] == ["FP4_MLA_E4M3_MAX_FINITE * 6.0"]
    # ... and the data-free value replaces it at import, next to the headroom check.
    assert [ast.unparse(node.value) for node in switched] == ["FP4_MLA_DATA_FREE_P_GLOBAL_SCALE"]
    switch = parents[switched[0]]
    assert _is_switch_test(switch) and parents[switch] is tree
    assert any(
        ast.unparse(stmt) == "check_fp4_mla_p_anchor_headroom(SMEM_P4_LAZY_ANCHOR_REBASE_LOG2)"
        for stmt in switch.body
    )
    imported = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None
        for alias in node.names
    }
    assert {
        "FP4_MLA_DATA_FREE_P_GLOBAL_SCALE",
        "FP4_MLA_DATA_FREE_SCALES",
        "check_fp4_mla_p_anchor_headroom",
    } <= imported


@pytest.mark.parametrize("path", _KERNEL_MODULES, ids=lambda p: p.name)
def test_kernel_lazy_anchor_default_fits_the_data_free_headroom(static_pkg, path):
    """The decode's default rebase threshold lets p reach at most 2 ** headroom."""
    (assignment,) = _assignments_to(_module_tree(path), "SMEM_P4_LAZY_ANCHOR_REBASE_LOG2")
    call = assignment.value
    assert ast.unparse(call.func) == "_initial_float_from_argv"
    assert call.args[0].value == "--lazy-anchor-threshold-log2"
    assert call.args[1].value <= static_pkg.FP4_MLA_P_ANCHOR_HEADROOM_LOG2


def test_attention_metadata_fills_take_the_package_global_scales():
    """trtllm.py binds the Q and KV global scales from the package, so they follow the mode."""
    tree = _module_tree(_ROOT / "tensorrt_llm/_torch/attention_backend/trtllm.py")
    imported = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == "fp4_mla"
        for alias in node.names
    }
    assert {"FP4_MLA_Q_GLOBAL_SCALE", "FP4_MLA_KV_GLOBAL_SCALE"} <= imported
    fills = {
        ast.unparse(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fill_"
        and ast.unparse(node.func.value).startswith("self._fp4_mla_")
    }
    assert fills == {"FP4_MLA_Q_GLOBAL_SCALE", "FP4_MLA_KV_GLOBAL_SCALE"}


def test_static_workers_neither_log_nor_gather_the_scale_mode():
    """Only a data-free worker validates and records its mode (no log, no collective otherwise)."""
    tree = _module_tree(_PKG / "cache_manager.py")
    parents = _parents(tree)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "validate_fp4_mla_data_free_scales"
    ]
    records = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "fp4_mla_scale_mode"
            for target in node.targets
        )
    ]
    assert len(calls) == 1 and len(records) == 1
    assert all(_guarded_by_switch(node, parents) for node in calls + records)
    package = _module_tree(_PKG / "__init__.py")
    gathers = [
        function.name
        for function in package.body
        if isinstance(function, ast.FunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "mpi_allgather"
    ]
    assert gathers == ["validate_fp4_mla_data_free_scales"]


# --------------------------------------------------------------------------------------------------
# Rank and backend validation of a data-free worker
# --------------------------------------------------------------------------------------------------
def test_scale_mode_fingerprints(static_pkg, data_free_pkg):
    assert static_pkg.fp4_mla_scale_mode_name() == "static"
    assert data_free_pkg.fp4_mla_scale_mode_name() == "data_free"
    assert static_pkg.fp4_mla_scale_mode_fingerprint() == ("static", 6.72, 89.6, 2688.0)
    assert data_free_pkg.fp4_mla_scale_mode_fingerprint() == ("data_free", 1.0, 1.0, 1344.0)


def test_scale_mode_consistency_check(static_pkg, data_free_pkg):
    free = data_free_pkg.fp4_mla_scale_mode_fingerprint()
    static = static_pkg.fp4_mla_scale_mode_fingerprint()
    data_free_pkg.check_fp4_mla_scale_mode_consistency([free] * 4)
    data_free_pkg.check_fp4_mla_scale_mode_consistency([list(free)] * 2)  # as sent over the wire
    with pytest.raises(RuntimeError, match="differs across ranks"):
        data_free_pkg.check_fp4_mla_scale_mode_consistency([free, static, free])


def test_validation_logs_the_mode_and_accepts_the_single_process_gather(monkeypatch):
    pkg = _load_fp4_mla("1")
    gathered = []
    monkeypatch.setattr(pkg, "mpi_allgather", lambda obj: gathered.append(obj) or obj)
    pkg.validate_fp4_mla_data_free_scales("cutedsl", context_only=False)
    assert gathered == [("data_free", 1.0, 1.0, 1344.0)]
    (line,) = pkg.logger.lines
    assert "FP4 MLA global-scale mode: data_free (q=1, kv=1, p=1344; " in line


def test_validation_compares_the_ranks_of_a_worker(monkeypatch):
    pkg = _load_fp4_mla("1")
    free = pkg.fp4_mla_scale_mode_fingerprint()
    monkeypatch.setattr(pkg, "mpi_allgather", lambda obj: [obj] * 8)
    pkg.validate_fp4_mla_data_free_scales("cutedsl", context_only=False)
    static = ("static", 6.72, 89.6, 2688.0)
    monkeypatch.setattr(pkg, "mpi_allgather", lambda obj: [free] * 7 + [static])
    with pytest.raises(RuntimeError, match="differs across ranks"):
        pkg.validate_fp4_mla_data_free_scales("cutedsl", context_only=True)


def test_validation_rejects_the_triton_decode(data_free_pkg):
    with pytest.raises(ValueError, match="cutedsl"):
        data_free_pkg.validate_fp4_mla_data_free_scales("triton", context_only=False)
    # A context-only cache runs no decode.
    data_free_pkg.validate_fp4_mla_data_free_scales("triton", context_only=True)
    data_free_pkg.validate_fp4_mla_data_free_scales("cutedsl", context_only=False)


# --------------------------------------------------------------------------------------------------
# Reference quantizer (the FP4 MLA cache writer, fp4_mla_kernels.py) and its E4M3 window
# --------------------------------------------------------------------------------------------------
def e2m1_round(x):
    """Round to the nearest E2M1 value (sign-magnitude), saturating at 6."""
    mag = x.abs().clamp(max=FP4_MAX)
    idx = (mag.unsqueeze(-1) - E2M1).abs().argmin(dim=-1)
    return torch.sign(x) * E2M1[idx]


def e4m3_round(x):
    """FP32 -> E4M3 (round to nearest even, subnormals kept) -> FP32; x must be in [0, 448]."""
    return x.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)


def block_quant_dequant(blocks, g, *, rounded_encode=False):
    """NVFP4 quantize/dequantize of rows of 16 values with global scale ``g``, as the writer does.

    local = amax / 6 (1 for an all-zero block); stored = E4M3(min(local * g, 448)); the codes use
    the unrounded ``local`` (the latent path) or, with ``rounded_encode``, stored / g (the RoPE
    residual path); decode = code * stored / g. Returns (dequantized, stored_scale).
    """
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    local = torch.where(amax > 0, amax / FP4_MAX, torch.ones_like(amax))
    stored = e4m3_round(torch.clamp(local * g, max=E4M3_MAX))
    enc = stored / g if rounded_encode else local
    safe = torch.where(enc > 0, enc, torch.ones_like(enc))
    codes = e2m1_round(blocks / safe)
    return codes * stored / g, stored


def rel_rmse(ref, got):
    return float((got - ref).pow(2).sum().sqrt() / ref.pow(2).sum().sqrt().clamp(min=1e-30))


def synthetic_blocks(amax, n=4096, seed=0):
    """``n`` blocks of 16 Gaussian values rescaled so each block has the same amax."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 16, generator=gen)
    return x / x.abs().amax(dim=-1, keepdim=True) * amax


def test_representable_windows():
    """The block-amax window of a global scale g in the tensor's own units: [6 * 2^-6 / g, 2688 / g]."""
    assert 448.0 * 6.0 / G_STATIC_KV == pytest.approx(30.0)
    assert 448.0 * 6.0 / G_STATIC_Q == pytest.approx(400.0)
    assert E4M3_MIN_NORMAL * 6.0 / 1.0 == pytest.approx(0.09375)
    assert 448.0 * 6.0 / 1.0 == 2688.0


def test_static_attenuates_above_30_and_data_free_does_not():
    amax = 100.0  # above the static KV clip (30), far below the data-free one (2688)
    blocks = synthetic_blocks(amax, n=256)
    deq_static, _ = block_quant_dequant(blocks, G_STATIC_KV)
    deq_free, _ = block_quant_dequant(blocks, 1.0)
    ratio = (deq_static * blocks).sum() / (blocks * blocks).sum()
    assert float(ratio) == pytest.approx(30.0 / amax, rel=0.1)
    assert rel_rmse(blocks, deq_free) < 0.15
    assert rel_rmse(blocks, deq_static) > 0.5


def test_data_free_attenuates_above_2688():
    """The data-free clip: blocks above amax 2688 are scaled down by 2688 / amax, like static at 30."""
    blocks = synthetic_blocks(10000.0, n=64)
    deq, _ = block_quant_dequant(blocks, 1.0)
    ratio = float((deq * blocks).sum() / (blocks * blocks).sum())
    assert ratio == pytest.approx(2688.0 / 10000.0, rel=0.1)


def test_data_free_flushes_blocks_below_half_the_smallest_subnormal():
    blocks = synthetic_blocks(0.002, n=64)  # local = 3.3e-4 < 2^-10: stored scale 0
    deq, stored = block_quant_dequant(blocks, 1.0)
    assert float(stored.max()) == 0.0
    assert float(deq.abs().max()) == 0.0


@pytest.mark.parametrize("c", [2.0**-3, 2.0**4])
def test_data_free_is_scale_invariant_inside_the_window(c):
    """Inside the normal window a power-of-two rescale of the input rescales the decode exactly."""
    blocks = synthetic_blocks(1.0)
    base, _ = block_quant_dequant(blocks, 1.0)
    scaled, _ = block_quant_dequant(blocks * c, 1.0)
    assert torch.equal(base * c, scaled)


@pytest.mark.parametrize("amax", [0.2, 1.0, 7.0, 40.0, 300.0])
def test_power_of_two_global_scales_are_bitwise_equivalent(amax):
    """E4M3 rounding commutes with a power-of-two factor away from the ends of the range."""
    blocks = synthetic_blocks(amax)
    base, _ = block_quant_dequant(blocks, 1.0)
    for g in (2.0, 16.0, 64.0):
        scaled, stored = block_quant_dequant(blocks, g)
        if float(stored.max()) < E4M3_MAX and float(stored[stored > 0].min()) >= E4M3_MIN_NORMAL:
            assert torch.equal(base, scaled), g


@pytest.mark.parametrize("g", [1.0, G_STATIC_KV, G_STATIC_Q])
def test_decode_error_is_bounded_by_the_e2m1_step_and_the_gain_error(g):
    amax = 3.0 if g != G_STATIC_Q else 20.0
    blocks = synthetic_blocks(amax)
    deq, stored = block_quant_dequant(blocks, g)
    local = blocks.abs().amax(dim=-1, keepdim=True) / FP4_MAX
    gain = stored / g / local  # decoded scale / encode scale, within E4M3 rounding of 1
    assert float((gain - 1).abs().max()) <= 2.0**-4 + 1e-6
    err = (deq - blocks).abs()
    bound = 1.0 * local * gain + blocks.abs() * (gain - 1).abs()
    assert bool((err <= bound * (1 + 1e-5) + 1e-9).all())


def test_gain_error_bound_does_not_depend_on_the_global_scale():
    """Unrounded encode vs E4M3-rounded decode: the gain error is at most 2^-4 in both modes."""
    blocks = synthetic_blocks(2.0, n=20000)
    local = blocks.abs().amax(dim=-1, keepdim=True) / FP4_MAX
    for g in (1.0, G_STATIC_KV):
        _, stored = block_quant_dequant(blocks, g)
        assert float((stored / g / local - 1).abs().max()) <= 2.0**-4 + 1e-6, g


def test_rounded_encode_has_no_gain_error():
    """Encoding with the stored (rounded) scale, as the RoPE residual path does, is not worse."""
    blocks = synthetic_blocks(2.0, n=4096)
    for g in (1.0, G_STATIC_KV):
        unrounded, _ = block_quant_dequant(blocks, g, rounded_encode=False)
        rounded, _ = block_quant_dequant(blocks, g, rounded_encode=True)
        assert rel_rmse(blocks, rounded) <= rel_rmse(blocks, unrounded) * 1.02, g


# --------------------------------------------------------------------------------------------------
# Q quantizer floor (fp4_mla_kernels.py: scale = max(amax / 6, 2^-9) on the global-scaled block)
# --------------------------------------------------------------------------------------------------
Q_SCALE_FLOOR = 2.0**-9


def q_quant_dequant(blocks):
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = e4m3_round(torch.clamp(amax / FP4_MAX, min=Q_SCALE_FLOOR))
    return e2m1_round(blocks / scale) * scale, scale


def test_q_scale_is_floored_not_flushed():
    deq, scale = q_quant_dequant(synthetic_blocks(0.002, n=64))
    assert float(scale.min()) == Q_SCALE_FLOOR
    assert float(deq.abs().max()) > 0.0
    # The floor sits at amax 6 * 2^-9 = 0.0117 / g in raw units: 0.0117 data-free, 0.0017 static.
    assert 6.0 * Q_SCALE_FLOOR / 1.0 == pytest.approx(0.0117, abs=1e-4)
    assert 6.0 * Q_SCALE_FLOOR / G_STATIC_Q == pytest.approx(0.0017, abs=1e-4)


def test_q_keeps_blocks_that_the_kv_writer_flushes():
    """At amax 0.004 (global scale 1) the KV writer flushes the block; the Q quantizer keeps it."""
    blocks = synthetic_blocks(0.004, n=64)
    kv, stored = block_quant_dequant(blocks, 1.0)
    q, _ = q_quant_dequant(blocks)
    assert float(stored.max()) == 0.0 and float(kv.abs().max()) == 0.0
    assert float(q.abs().max()) > 0.0


# --------------------------------------------------------------------------------------------------
# Attention-level reference: Q, K and V quantized, the P operand, the PV normalization
# --------------------------------------------------------------------------------------------------
def tile_quant_dequant(latent, g):
    """K/V latent [T, 512]: 16-token x 16-dim tiles share one scale (the writer's tile scale)."""
    t, d = latent.shape
    tiles = latent.reshape(t // 16, 16, d // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)
    deq, _ = block_quant_dequant(tiles, g)
    return deq.reshape(t // 16, d // 16, 16, 16).permute(0, 2, 1, 3).reshape(t, d)


def row_quant_dequant(x, g):
    """RoPE dims and Q: one scale per row per 16 dims."""
    r, d = x.shape
    deq, _ = block_quant_dequant(x.reshape(-1, 16), g)
    return deq.reshape(r, d)


def fp4_attention(q, latent, rope_k, g_q, g_kv, p_global):
    """One head of FP4 MLA decode with the CuTe DSL scale algebra. q: [H, 576], latent: [T, 512]."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    kq = tile_quant_dequant(latent, g_kv)
    rq = row_quant_dequant(rope_k, g_kv)
    qq = row_quant_dequant(q, g_q)
    s = (qq[:, :512] @ kq.T + qq[:, 512:] @ rq.T) * scale
    p = torch.exp(s - s.amax(dim=-1, keepdim=True))  # in (0, 1]
    denom = p.sum(dim=-1, keepdim=True)
    pscale = p_global / g_kv  # the decode's PV-only P operand factor
    pb = (p * pscale).reshape(p.shape[0], -1, 16)
    pa = pb.amax(dim=-1, keepdim=True)
    ps = e4m3_round(torch.clamp(pa / FP4_MAX, max=E4M3_MAX))
    safe = torch.where(pa > 0, pa / FP4_MAX, torch.ones_like(pa))
    p_op = (e2m1_round(pb / safe) * ps).reshape_as(p)
    # V's stored scale carries g_kv: PV accumulates p_op * (v * g_kv); the output cancels both.
    return (p_op @ (kq * g_kv)) / (denom * pscale * g_kv)


def fp32_attention(q, latent, rope_k):
    scale = 1.0 / math.sqrt(q.shape[-1])
    s = (q[:, :512] @ latent.T + q[:, 512:] @ rope_k.T) * scale
    return torch.softmax(s, dim=-1) @ latent


def make_case(seed, t=512, h=16, latent_sigma=1.0, q_sigma=3.0, rope_sigma=1.0, outliers=0):
    gen = torch.Generator().manual_seed(seed)
    latent = torch.randn(t, 512, generator=gen) * latent_sigma
    rope = torch.randn(t, 64, generator=gen) * rope_sigma
    q = torch.randn(h, 576, generator=gen) * q_sigma
    for i in range(outliers):  # massive-activation tokens
        latent[i * 7 % t] *= 40.0
    return q, latent, rope


@pytest.mark.parametrize("latent_sigma,q_sigma", [(0.3, 1.0), (1.0, 3.0), (3.0, 10.0), (1.0, 40.0)])
def test_attention_data_free_is_not_worse_than_static_in_range(latent_sigma, q_sigma):
    q, latent, rope = make_case(1, latent_sigma=latent_sigma, q_sigma=q_sigma)
    ref = fp32_attention(q, latent, rope)
    e_s = rel_rmse(ref, fp4_attention(q, latent, rope, G_STATIC_Q, G_STATIC_KV, 2688.0))
    e_f = rel_rmse(ref, fp4_attention(q, latent, rope, 1.0, 1.0, 1344.0))
    # A large Q sigma makes the softmax near one-hot, which amplifies score error in both modes.
    assert e_f <= e_s * 1.15 + 0.02, (e_s, e_f)


def test_attention_data_free_survives_outliers_that_break_static():
    """Latent blocks above the static clip (30): static attenuates them, data-free keeps them."""
    q, latent, rope = make_case(2, latent_sigma=1.0, outliers=6)
    assert float(latent.abs().amax()) > 30.0
    ref = fp32_attention(q, latent, rope)
    static = fp4_attention(q, latent, rope, G_STATIC_Q, G_STATIC_KV, 2688.0)
    free = fp4_attention(q, latent, rope, 1.0, 1.0, 1344.0)
    assert rel_rmse(ref, free) < rel_rmse(ref, static)


def test_output_normalization_cancels_every_global_scale():
    """Without the FP4 grid, the P operand, V scale and output normalization are exact for any g."""
    q, latent, rope = make_case(3)
    ref = fp32_attention(q, latent, rope)
    s = (q[:, :512] @ latent.T + q[:, 512:] @ rope.T) / math.sqrt(576)
    p = torch.exp(s - s.amax(-1, keepdim=True))
    for g_kv, p_global in ((1.0, 1344.0), (G_STATIC_KV, 2688.0), (16.0, 480.0)):
        pscale = p_global / g_kv
        out = ((p * pscale) @ (latent * g_kv)) / (p.sum(-1, keepdim=True) * pscale * g_kv)
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-5)


def test_p_operand_saturation_threshold():
    """The P block scale saturates at p_max = 448 * 6 / (P / g_kv): 89.6 static, 2 data-free."""
    assert 448.0 * 6.0 / (2688.0 / G_STATIC_KV) == pytest.approx(89.6)
    assert 448.0 * 6.0 / (1344.0 / 1.0) == pytest.approx(2.0)


def _table_block_error():
    amaxes = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3]
    rows = ["| block amax | g=1 | static KV (g=89.6) | static Q (g=6.72) |", "|---|---|---|---|"]
    for amax in amaxes:
        blocks = synthetic_blocks(amax, n=2048)
        errors = [
            rel_rmse(blocks, block_quant_dequant(blocks, g)[0])
            for g in (1.0, G_STATIC_KV, G_STATIC_Q)
        ]
        rows.append(f"| {amax:g} | " + " | ".join(f"{e:.4f}" for e in errors) + " |")
    return "\n".join(rows)


def _table_attention():
    rows = [
        "| latent sigma / Q sigma / outlier tokens | static rel RMSE | data-free rel RMSE |",
        "|---|---|---|",
    ]
    cases = ((0.1, 0.3, 0), (0.3, 1.0, 0), (1.0, 3.0, 0), (3.0, 10.0, 0), (1.0, 3.0, 6))
    for latent_sigma, q_sigma, outliers in cases + ((1.0, 40.0, 0), (0.03, 0.1, 0)):
        errors = {"static": [], "free": []}
        for seed in range(4):
            q, latent, rope = make_case(
                seed,
                latent_sigma=latent_sigma,
                q_sigma=q_sigma,
                rope_sigma=latent_sigma,
                outliers=outliers,
            )
            ref = fp32_attention(q, latent, rope)
            errors["static"].append(
                rel_rmse(ref, fp4_attention(q, latent, rope, G_STATIC_Q, G_STATIC_KV, 2688.0))
            )
            errors["free"].append(rel_rmse(ref, fp4_attention(q, latent, rope, 1.0, 1.0, 1344.0)))
        rows.append(
            f"| {latent_sigma:g} / {q_sigma:g} / {outliers} | "
            f"{sum(errors['static']) / 4:.4f} | {sum(errors['free']) / 4:.4f} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    print("Block round-trip relative RMSE (Gaussian 16-blocks, fixed block amax)\n")
    print(_table_block_error())
    print("\nAttention output relative RMSE vs FP32 (1 head, 16 q rows, 512 tokens)\n")
    print(_table_attention())
