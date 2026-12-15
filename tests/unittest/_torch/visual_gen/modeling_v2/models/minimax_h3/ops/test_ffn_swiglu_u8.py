# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 SM100 U8 GateUp+SwiGLU kernel inside H3GateUpSwiGLU: resolution at load, routing
by row count, byte equality across the row range; to_out keeps its dispatch."""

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
    ffn_swiglu as ffn_swiglu_op_module,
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
U8_MIN = ffn_swiglu_cute_u8_module.U8_MIN_ROWS
U8_MAX = ffn_swiglu_cute_u8_module.U8_MAX_ROWS
BANDED_MIN = ffn_swiglu_cute_u8_module.BANDED_THRESHOLD
# The admitted range at every Ulysses size: both ends, both sides of the band threshold, tile
# boundaries and uneven tails (the per-rank trunk rows at Ulysses 8, 4 and 2 included).
RANGE_ROWS = (
    U8_MIN,
    U8_MIN + 1,
    1280,
    2047,
    2369,
    *U8_ROWS,
    BANDED_MIN - 1,
    BANDED_MIN,
    BANDED_ROWS,
    6143,
    7000,
    U8_MAX - 1,
    U8_MAX,
)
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


class _Proj(SimpleNamespace):
    """A projection as ``supports_projection`` sees it at load."""

    def __init__(self, out_features=GATE_UP_N, in_features=HIDDEN, device=None):
        super().__init__(
            has_any_quant=False,
            tp_size=1,
            has_bias=False,
            in_features=in_features,
            out_features=out_features,
        )
        if device is not None:
            self.weight = SimpleNamespace(is_cuda=True, device=device)


@pytest.fixture
def sm100_selection(monkeypatch):
    """A CPU stand-in for CUDA devices whose architectures ``state.caps`` gives (device 0 SM100
    unless a test says otherwise), with the U8 kernel present; records compiles and log lines."""
    state = SimpleNamespace(
        variants=frozenset({False, True}), compiles=[], said=[], caps={0: (10, 0)}, current=0
    )
    monkeypatch.setattr(ffn_swiglu_op_module, "_u8_variants", {})
    monkeypatch.setattr(ffn_swiglu_op_module, "ffn_swiglu_rubin_available", lambda d=None: False)
    monkeypatch.setattr(ffn_swiglu_op_module, "ffn_swiglu_cute_available", lambda d=None: True)
    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state.current)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: state.caps[d.index])
    monkeypatch.setattr(ffn_swiglu_op_module.torch.distributed, "is_initialized", lambda: False)

    def variants(device):
        state.compiles.append(device.index)
        return state.variants

    monkeypatch.setattr(ffn_swiglu_op_module, "ffn_swiglu_cute_u8_variants", variants)
    monkeypatch.setattr(ffn_swiglu_op_module.logger, "info", state.said.append)
    return state


@pytest.mark.cpu_only
def test_load_resolves_the_variants_once_per_device_for_the_kernel_shape(sm100_selection):
    """Every H3-shape projection on a device shares one resolution; other shapes resolve none."""
    op = ffn_swiglu_op_module.h3_gate_up_swiglu
    assert op.supports_projection(_Proj(out_features=32, in_features=12)) is False
    assert sm100_selection.compiles == []
    assert op.supports_projection(_Proj())
    assert op.supports_projection(_Proj())
    assert sm100_selection.compiles == [0]
    assert ffn_swiglu_op_module._u8_variants == {0: frozenset({False, True})}
    assert len(sm100_selection.said) == 1
    assert "U8 kernel takes 1024 to 5119 and 5120 to 8192 rows" in sm100_selection.said[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("rank", "variants", "expected"),
    [
        (0, frozenset({True}), "U8 kernel takes 5120 to 8192 rows"),
        (3, frozenset({False, True}), None),
        (0, frozenset(), None),
    ],
    ids=["banded-only", "rank3", "none-compiled"],
)
def test_load_reports_the_resolved_rows_on_rank0(
    monkeypatch, sm100_selection, rank, variants, expected
):
    monkeypatch.setattr(ffn_swiglu_op_module.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(ffn_swiglu_op_module.torch.distributed, "get_rank", lambda: rank)
    sm100_selection.variants = variants
    ffn_swiglu_op_module.h3_gate_up_swiglu.supports_projection(_Proj())
    if expected is None:
        assert sm100_selection.said == []
    else:
        assert len(sm100_selection.said) == 1 and expected in sm100_selection.said[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize("cute_dsl", [True, False], ids=["sm90", "no-cute-dsl"])
def test_no_resolution_without_the_u8_kernel(monkeypatch, sm100_selection, cute_dsl):
    """Off SM100, or without CuTe-DSL, nothing compiles and every call keeps its kernel."""
    sm100_selection.caps = {0: (9, 0) if cute_dsl else (10, 0)}
    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_CUTE_DSL_AVAILABLE", cute_dsl)
    assert ffn_swiglu_op_module.h3_gate_up_swiglu.supports_projection(_Proj())
    assert sm100_selection.compiles == [] and ffn_swiglu_op_module._u8_variants == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("caps", "current", "device", "compiled_on"),
    [
        ({0: (10, 3), 1: (10, 0)}, 0, torch.device("cuda", 1), [1]),
        ({0: (10, 0), 1: (10, 3)}, 0, torch.device("cuda", 1), []),
        ({0: (10, 3), 1: (10, 0)}, 1, None, [1]),
        ({0: (10, 3), 1: (10, 0)}, 1, torch.device("cuda"), [1]),
        ({0: (10, 0), 1: (10, 3)}, 1, None, []),
    ],
    ids=[
        "sm103-dev0-sm100-proj",
        "sm100-dev0-sm103-proj",
        "no-weight-current-sm100",
        "no-index-current-sm100",
        "no-weight-current-sm103",
    ],
)
def test_load_checks_the_architecture_of_the_projection_device(
    sm100_selection, caps, current, device, compiled_on
):
    """The load check asks about the projection's device (the current device when the weight has
    none or no index), not device 0: mixed architectures neither skip an SM100 projection nor
    compile for another architecture."""
    sm100_selection.caps, sm100_selection.current = caps, current
    assert ffn_swiglu_op_module.h3_gate_up_swiglu.supports_projection(_Proj(device=device))
    assert sm100_selection.compiles == compiled_on
    assert ffn_swiglu_op_module._u8_variants == {i: frozenset({False, True}) for i in compiled_on}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("variants", "device", "u8_rows"),
    [
        (frozenset({False, True}), 0, {U8_MIN, 4720, BANDED_MIN - 1, BANDED_MIN, U8_MAX}),
        (frozenset({False}), 0, {U8_MIN, 4720, BANDED_MIN - 1}),
        (frozenset(), 0, set()),
        (frozenset({False, True}), 1, set()),
    ],
    ids=["both-variants", "unbanded-only", "none-compiled", "other-device"],
)
def test_call_routes_by_rows_and_the_variants_resolved_at_load(
    monkeypatch, sm100_selection, variants, device, u8_rows
):
    """A call takes the U8 kernel only when its rows are in the admitted range and the variant
    for those rows compiled at load on its device; every other call takes the stock kernel."""
    sm100_selection.variants = variants
    ffn_swiglu_op_module.h3_gate_up_swiglu.supports_projection(_Proj())
    routed = []
    monkeypatch.setattr(
        ffn_swiglu_op_module, "ffn_swiglu_cute_u8", lambda x, w: routed.append(("u8", x.shape[0]))
    )
    monkeypatch.setattr(
        ffn_swiglu_op_module, "ffn_swiglu_cute", lambda x, w: routed.append(("stock", x.shape[0]))
    )
    w = SimpleNamespace(shape=(GATE_UP_N, HIDDEN))
    rows_seen = (
        U8_MIN - 1,
        U8_MIN,
        4720,
        BANDED_MIN - 1,
        BANDED_MIN,
        U8_MAX,
        U8_MAX + 1,
        512,
        9478,
    )
    for rows in rows_seen:
        x = SimpleNamespace(shape=(rows, HIDDEN), device=torch.device("cuda", device))
        ffn_swiglu_op_module.h3_gate_up_swiglu(x, w)
    assert routed == [("u8" if r in u8_rows else "stock", r) for r in rows_seen]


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
@pytest.mark.parametrize("rows", RANGE_ROWS)
def test_op_takes_the_u8_kernel_with_the_default_bytes_across_the_range(rows):
    """Selected by rows alone, the kernel runs at any Ulysses size: across the admitted range the
    op launches it once and returns the stock SM100 kernel's bytes."""
    assert ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8_available()
    op = ffn_swiglu_op_module.h3_gate_up_swiglu
    assert op.supports_projection(_Proj())
    assert ffn_swiglu_op_module._u8_variants[torch.cuda.current_device()] == frozenset(
        {False, True}
    )
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    x[: rows // 8, :] -= 60.0  # gates far below zero exercise the exponent clamp
    expected = ffn_swiglu_cute_module.ffn_swiglu_cute(x, w)
    with torch.inference_mode():
        got = op(x, w)
        names = _kernels(lambda: op(x, w))
    assert _launched(names, U8_KERNEL) == 1, names
    assert _launched(names, DEFAULT_GATE_UP_KERNEL) == 0, names
    assert _same_bits(got, expected)


@requires_sm100
@pytest.mark.parametrize("rows", (U8_MIN - 1, U8_MAX + 1))
def test_op_keeps_the_stock_kernel_outside_the_range(rows):
    op = ffn_swiglu_op_module.h3_gate_up_swiglu
    assert op.supports_projection(_Proj())
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    with torch.inference_mode():
        names = _kernels(lambda: op(x, w))
    assert _launched(names, U8_KERNEL) == 0, names
    assert _launched(names, DEFAULT_GATE_UP_KERNEL) == 1, names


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


@requires_sm100
def test_gated_mlp_built_with_the_fused_path_runs_the_u8_kernel():
    """A real ``GatedMLP`` built with the fused BF16 path on SM100: its load resolves both
    variants, and a forward at the Ulysses-8 trunk rows makes one U8 launch with stock bytes."""
    model_config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(backend="VANILLA"),
    )
    mlp = mlp_module.GatedMLP(
        hidden_size=HIDDEN,
        intermediate_size=GATE_UP_N // 2,
        bias=False,
        dtype=torch.bfloat16,
        config=model_config,
        fuse_bf16_gate_up_swiglu=True,
    ).cuda()
    assert mlp._fuse_gate_up_swiglu_static
    assert ffn_swiglu_op_module._u8_variants[torch.cuda.current_device()] == frozenset(
        {False, True}
    )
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

    The U8 kernel is selected inside the GateUp+SwiGLU op, which the attention component never
    calls, so it cannot change this dispatch. The GEMM is spied by weight identity, so a forward that bypassed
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
