# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DENSE_PIN and DEP_LOW_M on SM107, through the installed route. A dense MLP's MXFP8 gate_up_proj /
down_proj, installed by ``dense_pin.install`` either on TRT-LLM's MXFP8LinearMethod (the pin gives it
StockPinnedMxfp8LinearMethod) or after DEP_DENSE_MXFP8's hand-off install (its DepMerge methods take the handle on
their stock branch), run their GEMM outside the hand-off, where the stock apply would run FlashInfer's MXFP8 runner,
at the frozen pinned tactic of the bucket from the projection's row floor (bitwise the stock apply from 33 rows) and
below it, up to 32 rows, on FlashInfer's SM100 low-M runner, each row count bitwise the independently launched GEMM the
fork point served there. DEP_LOW_M's install gives a projection without a pin entry (a shared expert's), a routed
drafter weight, and a hand-off method's FlashInfer fallback the low-M runner up to 32 rows. Controls: while the
autotuner runs and with the pin table off, nothing pinned launches (and with the table off the method is not
swapped). Under the engine's unified MXFP8 backend choice a handle launches only where that choice is FlashInfer's CuTe
DSL GEMM: with the backend not allowed, or another backend selected, the call is bitwise the stock unified route."""

import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    dense_mxfp8,
    dense_pin,
    drafter_mxfp8,
    low_m_pin,
    merge_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as pin,
)
from tensorrt_llm._torch.modules import linear as _linear
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="SM107 (Rubin) only"
)

HIDDEN, WIDTH = 6144, 12288
PROJECTIONS = (("gate_up_proj", HIDDEN), ("down_proj", WIDTH))


def _mlp(width, shared=False, seed=7):
    """An M3.1 MXFP8 SwiGLU MLP of intermediate ``width`` (random E4M3 weights) and its model config."""
    from transformers.configuration_utils import PretrainedConfig

    import tensorrt_llm._torch.custom_ops  # noqa: F401
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_minimaxm3 import _build_swiglu_oai_dense_mlp
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    config = PretrainedConfig()
    config.hidden_size, config.intermediate_size = HIDDEN, width
    config.swiglu_alpha, config.swiglu_limit = 1.702, 7.0
    config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=1, tp_size=1),
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8),
    )
    model_config.extra_attrs = {}
    mlp = _build_swiglu_oai_dense_mlp(
        model_config=model_config, intermediate_size=width, layer_idx=0, is_shared_expert=shared
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for linear in (mlp.gate_up_proj, mlp.down_proj):
            out_f, in_f = linear.weight.shape
            w = torch.randn((out_f, in_f), generator=gen, device="cuda") * in_f**-0.5 * 16.0
            linear.weight.copy_(w.to(torch.float8_e4m3fn))
            scale = torch.randint(
                118, 124, (linear.weight_scale.numel(),), generator=gen, device="cuda"
            )
            linear.weight_scale.copy_(scale.to(torch.uint8))
    return mlp, model_config


def _flashinfer_on(*projs):
    """The projections' GEMMs on FlashInfer's runner in decode-graph capture, as the warmup leaves them."""
    for proj in projs:
        assert proj.quant_method.enable_flashinfer_auto()
        proj.quant_method.mark_flashinfer_autotuned()


def _layer(monkeypatch, handoff: bool):
    """The M3.1 dense layer: post-attention norm + MXFP8 MLP, the hand-offs installed by ``dense_mxfp8.install`` when
    ``handoff``, then ``dense_pin.install``. Returns the MLP and the pin's count."""
    from tensorrt_llm._torch.modules.rms_norm import RMSNorm

    for name, value in {
        "_BUFFERS": {},
        "_WIDTHS": set(),
        "_SWIGLU_EPI_MLPS": set(),
        "_LOGGED": set(),
    }.items():
        monkeypatch.setattr(dense_mxfp8, name, value)
    for slot in (dense_mxfp8.GATE_UP_SLOT, dense_mxfp8.DOWN_SLOT):
        slot.clear()
    mlp, model_config = _mlp(WIDTH)
    device = torch.device("cuda", torch.cuda.current_device())
    norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16, device=device)
    layer = types.SimpleNamespace(
        post_attention_layernorm=norm, mlp=mlp, block_sparse_moe=None, pre_feed_forward_fusion=False
    )
    if handoff:
        if dense_mxfp8.install([layer]) != 1:
            pytest.skip(
                f"DEP_DENSE_MXFP8 declines this layer: {dense_mxfp8.mlp_decline_reason(layer)}"
            )
        assert isinstance(mlp.gate_up_proj.quant_method, merge_mxfp8.DepMergeMxfp8LinearMethod)
    count = dense_pin.install([layer], model_config)
    _flashinfer_on(mlp.gate_up_proj, mlp.down_proj)
    return mlp, count


@pytest.fixture
def launches(monkeypatch):
    """What the frozen handles launched: a pinned tactic, or "low-M" for FlashInfer's SM100 low-M runner."""
    taken = []
    launch, low_m = pin._launch, pin.run_low_m

    def spy(*args):
        taken.append(args[-1])
        return launch(*args)

    def spy_low_m(*args):
        out = low_m(*args)
        if out is not None:
            taken.append("low-M")
        return out

    monkeypatch.setattr(pin, "_launch", spy)
    monkeypatch.setattr(pin, "run_low_m", spy_low_m)
    return taken


def _reference(q, sf, weight, weight_scale, tactic):
    """The GEMM the fork point served, launched directly on FlashInfer's CuTe DSL runners: the SM100 low-M runner at
    its default tactic (``tactic`` None, up to 32 rows), or the SM100 runner at the pinned ``tactic``."""
    from flashinfer.gemm import gemm_base as _gb

    if tactic is None:
        runner = _gb._cute_dsl_gemm_mxfp8_runner(10, 7, True, torch.bfloat16, low_m_only=True)
        tactic = -1
    else:
        major, minor = _gb.get_compute_capability(q.device)
        runner = _gb._cute_dsl_gemm_mxfp8_runner(major, minor, True, torch.bfloat16)
    workspace = _gb._get_cache_buf("mm_mxfp8_workspace", _gb.DEFAULT_WORKSPACE_SIZE, q.device)
    out = torch.empty((q.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=q.device)
    runner(inputs=[q, weight.t(), sf, weight_scale, torch.bfloat16, out, workspace], tactic=tactic)
    return out


def _rows(m, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(m, k, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)


class _Capture:
    """Decode-graph capture's MXFP8 context (``autotune``: the autotuner's pass instead)."""

    def __init__(self, autotune=False):
        self.autotune = autotune

    def __enter__(self):
        self.tokens = (
            _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.set(True),
            _linear._FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.set(self.autotune),
        )

    def __exit__(self, *exc):
        _linear._FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.reset(self.tokens[1])
        _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.reset(self.tokens[0])


def _check_served(proj, m, k, launches, tactic):
    """``proj(x)`` launches ``tactic`` (None: the low-M runner) and is bitwise its directly launched reference; from 33
    rows also bitwise the stock apply."""
    x = _rows(m, k, seed=m)
    launches.clear()
    with _Capture():
        ours = proj(x)
        stock = MXFP8LinearMethod.apply(proj.quant_method, proj, x, None)
    q, sf = _linear.mxfp8_quantize_activation(x)
    ref = _reference(q, sf, proj.weight, proj.weight_scale, tactic)
    assert launches == ["low-M" if tactic is None else tactic], m
    assert torch.equal(ours.view(torch.int16), ref.view(torch.int16)), m
    if m >= pin.MIN_ROWS:
        assert torch.equal(ours.view(torch.int16), stock.view(torch.int16)), m


ROWS = [1, 7, 8, 16, 17, 24, 32, 33, 58, 64, 65, 80, 128]


@pytest.mark.parametrize("handoff", [False, True], ids=["plain_mxfp8", "handoff_method"])
@pytest.mark.parametrize("m", ROWS)
def test_installed_dense_projections_serve_the_fork_point_gemm_bitwise(
    monkeypatch, launches, handoff, m
):
    """From the projection's row floor (gate_up 33, down 17) the pinned tactic of the bucket, below it up to 32 rows
    FlashInfer's SM100 low-M runner; every row count bitwise that GEMM launched directly."""
    mlp, count = _layer(monkeypatch, handoff)
    assert count == 2
    for name, k in PROJECTIONS:
        proj = getattr(mlp, name)
        assert merge_mxfp8.stock_pinned(proj), name
        if not handoff:
            assert type(proj.quant_method) is merge_mxfp8.StockPinnedMxfp8LinearMethod
        n = proj.weight.shape[0]
        floor = dense_pin.min_rows(name) or pin.MIN_ROWS
        tactic = dense_pin.DENSE_TACTICS[(n, k, pin._bucket(m))] if m >= floor else None
        _check_served(proj, m, k, launches, tactic)


SHARED_WIDTH = 1024  # gate_up [2048, 6144]: no pinned-table entry


@pytest.mark.parametrize("m", [1, 8, 16, 32])
def test_low_m_install_serves_a_shared_expert_projection(launches, m):
    """A shared expert's plain MXFP8 projection without a pin entry takes DEP_LOW_M's handle: up to 32 rows the low-M
    runner, bitwise its reference."""
    mlp, _ = _mlp(SHARED_WIDTH, shared=True, seed=11)
    counts = low_m_pin.install(mlp)
    assert counts == {"StockPinnedMxfp8LinearMethod": 2}
    _flashinfer_on(mlp.gate_up_proj, mlp.down_proj)
    _check_served(mlp.gate_up_proj, m, HIDDEN, launches, None)
    _check_served(mlp.down_proj, m, SHARED_WIDTH, launches, None)


def test_low_m_install_keeps_the_stock_apply_above_32_rows_without_a_pin_entry(launches):
    mlp, _ = _mlp(SHARED_WIDTH, shared=True, seed=11)
    low_m_pin.install(mlp)
    _flashinfer_on(mlp.gate_up_proj)
    x = _rows(64, HIDDEN, seed=64)
    with _Capture():
        ours = mlp.gate_up_proj(x)
        stock = MXFP8LinearMethod.apply(mlp.gate_up_proj.quant_method, mlp.gate_up_proj, x, None)
    assert launches == []
    assert torch.equal(ours.view(torch.int16), stock.view(torch.int16))


@pytest.mark.parametrize("m", [1, 8, 24, 32])
def test_low_m_install_serves_the_drafter_cute_dsl_fallback(monkeypatch, launches, m):
    """A routed drafter weight of a shape no drafter kernel table holds falls back to FlashInfer's CuTe DSL GEMM; with
    DEP_LOW_M's handle that is the low-M runner up to 32 rows, bitwise its reference."""
    n, k = 2048, HIDDEN
    assert (n, k) not in drafter_mxfp8.DRAFT_LOWM_SHAPES
    assert (n, k) not in drafter_mxfp8.DRAFT_PREWAIT_SHAPES
    assert (n, k) not in drafter_mxfp8.DRAFT_PRESTAGE_SHAPES
    monkeypatch.setattr(drafter_mxfp8, "_LOW_M", {})
    gen = torch.Generator(device="cuda").manual_seed(5)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    wq, ws = torch.ops.trtllm.mxfp8_quantize(w, True)
    draft = torch.nn.Module()
    draft.proj = torch.nn.Module()
    draft.proj.__dict__[drafter_mxfp8.ATTR] = (wq, ws)
    assert low_m_pin.install(None, draft) == {"drafter": 1}
    q, sf = torch.ops.trtllm.mxfp8_quantize(_rows(m, k, seed=m), True)
    launches.clear()
    out = drafter_mxfp8.gemm(q, sf, wq, ws)
    assert launches == ["low-M"]
    assert torch.equal(out.view(torch.int16), _reference(q, sf, wq, ws, None).view(torch.int16))


@pytest.mark.parametrize("m", [1, 8, 24, 32])
def test_low_m_install_serves_the_hand_off_methods_flashinfer_fallback(monkeypatch, launches, m):
    """An o_proj on DEP_MERGE_MXFP8's hand-off method (installed by merge_mxfp8.install) whose hand-off GEMM no
    provider route takes: its FlashInfer fallback takes DEP_LOW_M's handle up to 32 rows, bitwise the low-M
    reference."""
    mlp, _ = _mlp(SHARED_WIDTH, shared=True, seed=13)
    o_proj = mlp.gate_up_proj  # [2048, 6144]: no provider, pre-wait or pinned route
    layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(o_proj=o_proj))
    assert merge_mxfp8.install([layer], lambda attn: True) == 1
    assert type(o_proj.quant_method) is merge_mxfp8.DepMergeMxfp8LinearMethod
    container = torch.nn.Module()
    container.o_proj = o_proj
    assert low_m_pin.install(container) == {"DepMergeMxfp8LinearMethod": 1}
    _flashinfer_on(o_proj)
    x = _rows(m, HIDDEN, seed=m)
    q, sf = _linear.mxfp8_quantize_activation(x)
    merge_mxfp8.SLOT.publish(x, q, sf)
    launches.clear()
    with _Capture():
        out = o_proj(x)
    assert merge_mxfp8.SLOT.pending is None
    assert launches == ["low-M"]
    ref = _reference(q, sf, o_proj.weight, o_proj.weight_scale, None)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_control_the_autotuner_pass_keeps_the_stock_apply(monkeypatch, launches):
    mlp, _ = _layer(monkeypatch, handoff=False)
    for name, k in PROJECTIONS:
        proj = getattr(mlp, name)
        for m in (8, 24, 64):
            with _Capture(autotune=True):
                assert proj.quant_method._stock_pinned(proj, _rows(m, k, seed=m), None) is None
    assert launches == []


@pytest.mark.parametrize("m", [8, 24, 64])
def test_control_the_table_off_installs_no_stock_pin(monkeypatch, launches, m):
    monkeypatch.setattr(pin, "ENABLED", False)
    mlp, count = _layer(monkeypatch, handoff=False)
    assert count == 0
    assert low_m_pin.install(mlp) == {}
    for name, k in PROJECTIONS:
        proj = getattr(mlp, name)
        assert type(proj.quant_method) is MXFP8LinearMethod, name
        assert not merge_mxfp8.stock_pinned(proj), name
        x = _rows(m, k, seed=m)
        with _Capture():
            ours = proj(x)
            stock = MXFP8LinearMethod.apply(proj.quant_method, proj, x, None)
        assert torch.equal(ours.view(torch.int16), stock.view(torch.int16)), (name, m)
    assert launches == []


@pytest.mark.parametrize("tune", [False, True], ids=["flashinfer_autotuned", "tune_mxfp8_backends"])
@pytest.mark.parametrize("m", [8, 24, 64])
def test_control_a_linear_no_m31_install_touched_keeps_the_backend_contract_under_capture(
    launches, tune, m
):
    """The frozen handles open only on the M3.1 DEP projections whose method the installs swapped. An MXFP8 linear no
    M3.1 install touched (another model's, or one the target declined) keeps the stock MXFP8 backend contract in
    decode-graph capture: its method class, no handle, no pinned or low-M launch, and the stock apply's output."""
    mlp, _ = _mlp(WIDTH)
    for name, k in PROJECTIONS:
        proj = getattr(mlp, name)
        _flashinfer_on(proj)
        proj.quant_method.tune_mxfp8_backends = tune
        assert type(proj.quant_method) is MXFP8LinearMethod, name
        assert not merge_mxfp8.stock_pinned(proj), name
        x = _rows(m, k, seed=100 + m)
        with _Capture():
            ours = proj(x)
            stock = MXFP8LinearMethod.apply(proj.quant_method, proj, x, None)
        assert torch.equal(ours.view(torch.int16), stock.view(torch.int16)), (name, m)
    assert launches == []


def _unified(monkeypatch, proj, allowed=None):
    """The projection in decode-graph capture with the engine's unified MXFP8 backend choice (the warmup's
    tune_mxfp8_backends), not FlashInfer's autotuned runner; ``allowed`` restricts its backends."""
    method = proj.quant_method
    monkeypatch.setattr(method, "_flashinfer_autotuned", False)
    monkeypatch.setattr(method, "tune_mxfp8_backends", True)
    if allowed is not None:
        monkeypatch.setattr(proj, "mxfp8_allowed_backends", tuple(allowed))
    assert method.backend == "auto"


def _select(monkeypatch, backend):
    """The unified MXFP8 GEMM selection of every bucket set to ``backend``'s fallback tactic (the quantize keeps its
    own)."""
    from tensorrt_llm._torch.custom_ops import torch_custom_ops as tco

    real = tco._choose_mxfp8_tactic

    def choose(custom_op, runner, inputs, tune=None):
        if custom_op == tco._MXFP8_GEMM_AUTOTUNED_OP:
            return (backend, -1)
        return real(custom_op, runner, inputs, tune)

    monkeypatch.setattr(tco, "_choose_mxfp8_tactic", choose)


def _stock_unified(proj, x):
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_quantize_gemm_autotuned

    return mxfp8_quantize_gemm_autotuned(
        x,
        proj.weight,
        proj.weight_scale,
        proj.dtype,
        tuple(proj.mxfp8_allowed_backends),
        tune=False,
    )


@pytest.mark.parametrize("m", [8, 64])
def test_unified_choice_without_cute_dsl_allowed_keeps_the_stock_route(monkeypatch, launches, m):
    """An installed projection whose allowed backends exclude FlashInfer's CuTe DSL GEMM: no handle launch, bitwise
    the unified route over that allowed set."""
    mlp, _ = _layer(monkeypatch, handoff=False)
    proj = mlp.gate_up_proj
    _unified(monkeypatch, proj, allowed=("trtllm_cutlass",))
    x = _rows(m, HIDDEN, seed=m)
    with _Capture():
        ours = proj(x)
        stock = _stock_unified(proj, x)
    assert launches == []
    assert torch.equal(ours.view(torch.int16), stock.view(torch.int16))


@pytest.mark.parametrize("m", [8, 64])
def test_unified_choice_of_another_backend_keeps_the_stock_route(monkeypatch, launches, m):
    """The unified selection of the bucket is another backend: no handle launch, bitwise the stock unified route."""
    mlp, _ = _layer(monkeypatch, handoff=False)
    proj = mlp.gate_up_proj
    _unified(monkeypatch, proj)
    _select(monkeypatch, "trtllm_cutlass")
    x = _rows(m, HIDDEN, seed=m)
    with _Capture():
        ours = proj(x)
        stock = _stock_unified(proj, x)
    assert launches == []
    assert torch.equal(ours.view(torch.int16), stock.view(torch.int16))


@pytest.mark.parametrize("handoff", [False, True], ids=["plain_mxfp8", "handoff_method"])
@pytest.mark.parametrize("m", [8, 64])
def test_unified_choice_of_cute_dsl_takes_the_handle(monkeypatch, launches, handoff, m):
    """The unified selection of the bucket is FlashInfer's CuTe DSL GEMM: the handle launches, bitwise the GEMM the
    fork point served (the low-M runner at 8 rows, the pinned tactic at 64)."""
    mlp, _ = _layer(monkeypatch, handoff)
    proj = mlp.gate_up_proj
    _unified(monkeypatch, proj)
    _select(monkeypatch, "flashinfer_cute_dsl")
    n = proj.weight.shape[0]
    tactic = dense_pin.DENSE_TACTICS[(n, HIDDEN, pin._bucket(m))] if m >= pin.MIN_ROWS else None
    x = _rows(m, HIDDEN, seed=m)
    with _Capture():
        ours = proj(x)
    q, sf = _linear.mxfp8_quantize_activation(x)
    ref = _reference(q, sf, proj.weight, proj.weight_scale, tactic)
    assert launches == ["low-M" if tactic is None else tactic]
    assert torch.equal(ours.view(torch.int16), ref.view(torch.int16))
