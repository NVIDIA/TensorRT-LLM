# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Ulysses-8 GateUp bundle: switch, routing and byte equality; to_out keeps its dispatch."""

from types import SimpleNamespace

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    attention as attention_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    linear_strategies as linear_strategies_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    mlp as mlp_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear_strategies import (
    H3Bf16LinearStrategy,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ffn_swiglu_cute as ffn_swiglu_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ffn_swiglu_cute_u8 as ffn_swiglu_cute_u8_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    u8_projection_bundle as u8_projection_module,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig

# Below the banded threshold: two 128-row tail blocks (18 * 256 + 131), one tail block
# (18 * 256 + 112, the Ulysses-8 trunk rows), and no tail (18 * 256).
U8_ROWS = (4739, 4720, 4608)
# 20 full 256-row tiles (one 18-row band and a partial second one) and a one-row tail.
BANDED_ROWS = ffn_swiglu_cute_u8_module.BANDED_THRESHOLD + 1
HIDDEN = 5376
TO_OUT_K = 7168
DOWN_K = 14336
GATE_UP_N = 28672
U8_KERNEL = "kernel_cutlass__swiglu"
DEFAULT_GATE_UP_KERNEL = "GateUpSwiGLU"
QUACK_KERNEL = "kernel_cutlass_kernel_quackgemm"


def _sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


requires_sm100 = pytest.mark.skipif(not _sm100(), reason="bundle kernels are SM100-only")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("env", "ulysses", "sm", "expected"),
    [
        ("1", 8, 100, True),
        ("0", 8, 100, False),
        ("", 8, 100, False),
        ("false", 8, 100, False),
        (None, 8, 100, True),
        (None, 4, 100, False),
        (None, 8, 107, False),
        ("1", 4, 100, False),
        ("1", 1, 100, False),
        ("1", 8, 103, False),
        ("1", 8, 107, False),
    ],
)
def test_switch_defaults_on_at_ulysses8_on_sm100(monkeypatch, env, ulysses, sm, expected):
    if env is None:
        monkeypatch.delenv(u8_projection_module.U8_PROJECTION_BUNDLE_ENV, raising=False)
    else:
        monkeypatch.setenv(u8_projection_module.U8_PROJECTION_BUNDLE_ENV, env)
    monkeypatch.setattr(u8_projection_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(u8_projection_module, "get_sm_version", lambda: sm)
    assert u8_projection_module.u8_projection_bundle_enabled(ulysses) is expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("rows", "expected"),
    [(1023, False), (1024, True), (4739, True), (8192, True), (8193, False), (9478, False)],
)
def test_rows_gate(rows, expected):
    assert u8_projection_module.u8_projection_rows_ok(rows) is expected


@pytest.mark.cpu_only
def test_variants_are_resolved_only_where_the_bundle_is_on(monkeypatch):
    """Off: nothing compiles. On: one resolution."""
    calls = []
    monkeypatch.setattr(
        u8_projection_module, "u8_projection_bundle_enabled", lambda size: size == 8
    )
    monkeypatch.setattr(u8_projection_module, "ffn_swiglu_cute_u8_available", lambda: True)
    monkeypatch.setattr(
        u8_projection_module,
        "ffn_swiglu_cute_u8_variants",
        lambda: calls.append(1) or frozenset({False, True}),
    )
    assert u8_projection_module.u8_projection_variants(4) == frozenset()
    assert calls == []
    assert u8_projection_module.u8_projection_variants(8) == frozenset({False, True})
    assert calls == [1]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("rank", "variants", "kept", "expected"),
    [
        (
            0,
            frozenset({False, True}),
            [True, True],
            "2 of 2 trunk MLPs use the U8 kernel for 1024 to 5119 and 5120 to 8192 rows",
        ),
        (
            0,
            frozenset({True}),
            [True, False],
            "1 of 2 trunk MLPs use the U8 kernel for 5120 to 8192 rows",
        ),
        (0, frozenset({False, True}), [False, False], "0 of 2 trunk MLPs use the U8 kernel"),
        (3, frozenset({False, True}), [True, True], None),
        (0, frozenset(), [False, False], None),
    ],
    ids=["all", "banded-only", "shape-mismatch", "rank3", "off"],
)
def test_load_reports_the_layers_that_kept_the_u8_kernel(
    monkeypatch, rank, variants, kept, expected
):
    """Rank 0 reports after the layers checked their shapes, so it never overstates U8 use."""
    said = []
    monkeypatch.setattr(u8_projection_module.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(u8_projection_module.torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(u8_projection_module.logger, "info", said.append)
    mlps = [SimpleNamespace(u8_projection_bundle=k) for k in kept]
    u8_projection_module.report_u8_projection_use(variants, mlps)
    if expected is None:
        assert said == []
    else:
        assert len(said) == 1 and expected in said[0], said


@pytest.mark.cpu_only
@pytest.mark.parametrize("shape_ok", [True, False])
def test_gated_mlp_keeps_the_variants_only_for_the_kernel_shape(monkeypatch, shape_ok):
    """The layer checks its projection's shape at load, against the projection it builds."""
    monkeypatch.setattr(
        mlp_module,
        "h3_gate_up_swiglu",
        SimpleNamespace(available=lambda: True, supports_projection=lambda proj: True),
    )
    shapes = []
    monkeypatch.setattr(
        mlp_module,
        "ffn_swiglu_cute_shape_ok",
        lambda weight_shape, in_features: shapes.append((weight_shape, in_features)) or shape_ok,
    )
    model_config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="VANILLA"),
    )
    mlp = mlp_module.GatedMLP(
        hidden_size=12,
        intermediate_size=16,
        bias=False,
        dtype=torch.bfloat16,
        config=model_config,
        fuse_bf16_gate_up_swiglu=True,
        u8_projection_variants=frozenset({False, True}),
    )
    assert shapes == [((32, 12), 12)]
    assert mlp.u8_projection_bundle is shape_ok
    assert mlp._u8_variants == (frozenset({False, True}) if shape_ok else frozenset())


def _kernels(fn) -> list[str]:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


def _same_bits(got: torch.Tensor, expected: torch.Tensor) -> bool:
    """BF16 equality of encodings: ``torch.equal`` takes -0.0 and +0.0 as equal."""
    return torch.equal(got.view(torch.int16), expected.view(torch.int16))


def _launched(names: list[str], prefix: str) -> int:
    return sum(name.startswith(prefix) for name in names)


def _activation(rows: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, k, generator=g, device="cuda") * 2.0).bfloat16()


def _weight(n: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(n, k, generator=g, device="cuda") * 0.02).bfloat16()


@requires_sm100
@pytest.mark.parametrize("rows", (*U8_ROWS, BANDED_ROWS))
def test_u8_gate_up_swiglu_launches_and_matches_default(rows):
    assert ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8_available()
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    x[: rows // 8, :] -= 60.0  # gates far below zero exercise the exponent clamp
    expected = ffn_swiglu_cute_module.ffn_swiglu_cute(x, w)
    got = ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w)
    names = _kernels(lambda: ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w))
    assert _launched(names, U8_KERNEL) == 1, names
    assert _launched(names, DEFAULT_GATE_UP_KERNEL) == 0, names
    assert _same_bits(got, expected)


@requires_sm100
def test_u8_gate_up_swiglu_oom_propagates_and_keeps_the_kernel(monkeypatch):
    rows = U8_ROWS[0]
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    align = ffn_swiglu_cute_u8_module._ensure_aligned_contiguous
    calls = []

    def oom_once(tensor, align_bytes=256):
        calls.append(1)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("one request's memory pressure")
        return align(tensor, align_bytes)

    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_ensure_aligned_contiguous", oom_once)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w)
    names = _kernels(lambda: ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w))
    assert _launched(names, U8_KERNEL) == 1, names


@requires_sm100
def test_u8_gate_up_swiglu_compile_failure_takes_the_stock_kernel(monkeypatch):
    rows = U8_ROWS[0]
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)

    def no_compile(dev, banded):
        raise ffn_swiglu_cute_u8_module.DSLBaseError("does not compile")

    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_get_compiled", no_compile)
    got = ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w)
    assert _same_bits(got, ffn_swiglu_cute_module.ffn_swiglu_cute(x, w))


@pytest.mark.cpu_only
@pytest.mark.parametrize("cute_present", (True, False), ids=["cute", "no-cute"])
def test_u8_compile_failure_is_reported_per_variant_and_not_remembered(monkeypatch, cute_present):
    """A failed variant is reported to the caller and not remembered; the other variant and a
    later check still compile. Without CuTe the handler does not name a CuTe exception."""
    if not cute_present:
        monkeypatch.delattr(ffn_swiglu_cute_u8_module, "DSLBaseError", raising=False)
        monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_COMPILE_ERRORS", (OSError,))
    attempts = []
    compiled = object()
    failing = {True}

    def compile_on(device, banded):
        attempts.append((device.index, banded))
        if banded in failing:
            raise OSError("does not compile")
        return compiled

    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_get_compiled", compile_on)
    dev = torch.device("cuda", 0)
    variants = ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8_variants
    assert variants(dev) == frozenset({False})
    assert ffn_swiglu_cute_u8_module._compiled_or_none(dev, U8_ROWS[0]) is compiled
    assert ffn_swiglu_cute_u8_module._compiled_or_none(dev, BANDED_ROWS) is None
    failing.clear()
    assert variants(dev) == frozenset({False, True})
    assert attempts == [(0, False), (0, True), (0, False), (0, True), (0, False), (0, True)]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("bundle", "variants", "expected"),
    [
        # Both variants compiled: U8 inside its row span, stock below and above it.
        (
            True,
            frozenset({False, True}),
            [("u8", 4739), ("u8", 4720), ("u8", BANDED_ROWS), ("stock", 512), ("stock", 9478)],
        ),
        # The banded variant did not compile at load: only banded rows go to stock.
        (
            True,
            frozenset({False}),
            [("u8", 4739), ("u8", 4720), ("stock", BANDED_ROWS), ("stock", 512), ("stock", 9478)],
        ),
        # Bundle off: every row count goes to stock.
        (
            False,
            frozenset(),
            [
                ("stock", 4739),
                ("stock", 4720),
                ("stock", BANDED_ROWS),
                ("stock", 512),
                ("stock", 9478),
            ],
        ),
    ],
    ids=["both-variants", "unbanded-only", "bundle-off"],
)
def test_gate_up_route_keeps_the_variants_its_layer_compiled(
    monkeypatch, bundle, variants, expected
):
    """The layer sends a call to the U8 kernel only when the bundle is on, the rows are in its span
    and the variant for those rows compiled at load; every other call takes the stock kernel."""
    routed = []
    monkeypatch.setattr(
        mlp_module, "ffn_swiglu_cute_u8", lambda x, w: routed.append(("u8", x.shape[0]))
    )
    monkeypatch.setattr(
        mlp_module, "h3_gate_up_swiglu", lambda x, w: routed.append(("stock", x.shape[0]))
    )
    mlp = _gated_mlp(bundle, torch.empty(0), variants=variants)
    for rows in (4739, 4720, BANDED_ROWS, 512, 9478):
        mlp._gate_up_swiglu(torch.empty((rows, 1)))
    assert routed == expected


@requires_sm100
def test_u8_gate_up_swiglu_misaligned_weight_takes_stock_kernel():
    rows = U8_ROWS[0]
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    storage = torch.empty(w.numel() + 64, dtype=w.dtype, device=w.device)
    misaligned = storage[8 : 8 + w.numel()].view_as(w)
    misaligned.copy_(w)
    names = _kernels(lambda: ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, misaligned))
    assert _launched(names, U8_KERNEL) == 0, names
    assert _same_bits(
        ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, misaligned),
        ffn_swiglu_cute_module.ffn_swiglu_cute(x, w),
    )


def _gated_mlp(
    bundle: bool, weight: torch.Tensor, variants: frozenset[bool] | None = None
) -> mlp_module.GatedMLP:
    mlp = mlp_module.GatedMLP.__new__(mlp_module.GatedMLP)
    torch.nn.Module.__init__(mlp)
    mlp.u8_projection_bundle = bundle
    mlp._u8_variants = (
        (frozenset({False, True}) if bundle else frozenset()) if variants is None else variants
    )
    mlp.gate_up_proj = SimpleNamespace(weight=weight)
    return mlp


@requires_sm100
def test_trunk_mlp_built_at_ulysses8_runs_the_u8_kernel(monkeypatch):
    """The trunk MLP as an H3 load at Ulysses 8 builds it: bundle on, both variants, one U8 launch."""
    monkeypatch.delenv(u8_projection_module.U8_PROJECTION_BUNDLE_ENV, raising=False)
    model_config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="VANILLA"),
    )
    variants = u8_projection_module.u8_projection_variants(8)
    assert variants == frozenset({False, True})
    mlp = mlp_module.GatedMLP(
        hidden_size=HIDDEN,
        intermediate_size=GATE_UP_N // 2,
        bias=False,
        dtype=torch.bfloat16,
        config=model_config,
        fuse_bf16_gate_up_swiglu=True,
        u8_projection_variants=variants,
    ).cuda()
    assert mlp.u8_projection_bundle
    assert mlp._u8_variants == variants
    with torch.no_grad():
        mlp.gate_up_proj.weight.copy_(_weight(GATE_UP_N, HIDDEN, seed=7))
        mlp.down_proj.weight.copy_(_weight(HIDDEN, GATE_UP_N // 2, seed=8))
    x = _activation(U8_ROWS[1], HIDDEN, seed=11).unsqueeze(0)
    with torch.inference_mode():
        got = mlp(x)
        names = _kernels(lambda: mlp(x))
        stock = ffn_swiglu_cute_module.ffn_swiglu_cute(x[0], mlp.gate_up_proj.weight)
        expected = mlp.down_proj(stock.unsqueeze(0))
    assert _launched(names, U8_KERNEL) == 1, names
    assert _launched(names, DEFAULT_GATE_UP_KERNEL) == 0, names
    assert _same_bits(got, expected)


@requires_sm100
def test_attention_forward_sends_to_out_through_quack(monkeypatch):
    """The real H3 attention forward sends ``to_out`` (7168 to 5376) through the QuACK BF16 GEMM.

    The bundle is a ``GatedMLP`` argument that the attention component never receives
    (``test_model_resolves_the_u8_bundle_once_and_hands_it_to_each_trunk_mlp``), so it cannot change
    this dispatch. The GEMM is spied by weight identity, so a forward that bypassed
    ``self.to_out[0]`` or sent it to another GEMM fails here.
    """
    model_config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="VANILLA"),
    )
    attention = attention_module.MiniMaxH3Attention(
        hidden_size=HIDDEN,
        num_attention_heads=TO_OUT_K // 128,
        attention_head_dim=128,
        qk_norm_eps=1e-5,
        model_config=model_config,
        layer_idx=0,
        module_name="test.attn",
    ).cuda()
    to_out = attention.to_out[0]
    assert isinstance(to_out._strategy, H3Bf16LinearStrategy)
    assert to_out._strategy.use_quack_bf16_gemm
    with torch.no_grad():
        for seed, param in enumerate(attention.parameters()):
            if param.ndim == 2:
                param.copy_(_weight(*param.shape, seed=seed))
            else:
                param.fill_(1.0)

    real_quack = linear_strategies_module.bf16_gemm_quack
    gemm_weights = []

    class _SpyQuack:
        def can_use(self, **kwargs):
            return real_quack.can_use(**kwargs)

        def __call__(self, x, weight):
            gemm_weights.append(weight)
            return real_quack(x, weight)

    monkeypatch.setattr(linear_strategies_module, "bf16_gemm_quack", _SpyQuack())
    seen = {}
    to_out.register_forward_hook(
        lambda module, args, out: seen.update(x=args[0].detach(), out=out.detach())
    )
    hidden_states = _activation(U8_ROWS[0], HIDDEN, seed=3).unsqueeze(0)
    with torch.inference_mode():
        got = attention(hidden_states)
        calls_per_forward = len(gemm_weights)
        names = _kernels(lambda: attention(hidden_states))
        expected = real_quack(seen["x"].reshape(-1, TO_OUT_K), to_out.weight)
    # One to_out GEMM per forward: the plain forward, then the profiled one.
    assert [w is to_out.weight for w in gemm_weights].count(True) == 2, len(gemm_weights)
    assert _launched(names, QUACK_KERNEL) == calls_per_forward, names
    assert _same_bits(got, seen["out"])
    assert _same_bits(got[0], expected)
