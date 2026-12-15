# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Ulysses-8 GateUp bundle: switch, routing and byte equality; to_out keeps its dispatch."""

from types import SimpleNamespace

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    linear as linear_module,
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

U8_ROWS = (4739, 4738)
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


def _kernels(fn) -> list[str]:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type.name == "CUDA"]


def _launched(names: list[str], prefix: str) -> int:
    return sum(name.startswith(prefix) for name in names)


def _activation(rows: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, k, generator=g, device="cuda") * 2.0).bfloat16()


def _weight(n: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(n, k, generator=g, device="cuda") * 0.02).bfloat16()


@requires_sm100
@pytest.mark.parametrize("rows", U8_ROWS)
def test_u8_gate_up_swiglu_launches_and_matches_default(rows):
    assert ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8_available()
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    x[: rows // 8, :] -= 60.0  # gates far below zero exercise the exponent clamp
    expected = ffn_swiglu_cute_module.ffn_swiglu_cute(x, w)
    got = ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w)
    names = _kernels(lambda: ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w))
    assert not ffn_swiglu_cute_u8_module._compile_failed_devices
    assert _launched(names, U8_KERNEL) == 1, names
    assert _launched(names, DEFAULT_GATE_UP_KERNEL) == 0, names
    assert torch.equal(got, expected)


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
    assert not ffn_swiglu_cute_u8_module._compile_failed_devices


@requires_sm100
def test_u8_gate_up_swiglu_compile_failure_turns_off_that_device_only(monkeypatch):
    rows = U8_ROWS[0]
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    device = torch.cuda.current_device()

    def no_compile(dev, banded):
        raise ffn_swiglu_cute_u8_module.DSLBaseError("does not compile")

    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_compile_failed_devices", set())
    monkeypatch.setattr(ffn_swiglu_cute_u8_module, "_get_compiled", no_compile)
    got = ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, w)
    assert ffn_swiglu_cute_u8_module._compile_failed_devices == {device}
    assert torch.equal(got, ffn_swiglu_cute_module.ffn_swiglu_cute(x, w))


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
    assert torch.equal(
        ffn_swiglu_cute_u8_module.ffn_swiglu_cute_u8(x, misaligned),
        ffn_swiglu_cute_module.ffn_swiglu_cute(x, w),
    )


def _gated_mlp(bundle: bool, weight: torch.Tensor) -> mlp_module.GatedMLP:
    mlp = mlp_module.GatedMLP.__new__(mlp_module.GatedMLP)
    torch.nn.Module.__init__(mlp)
    mlp.u8_projection_bundle = bundle
    mlp.gate_up_proj = SimpleNamespace(weight=weight)
    return mlp


@requires_sm100
@pytest.mark.parametrize(
    ("bundle", "rows", "u8"),
    [
        (True, 4739, True),
        (True, 4738, True),
        (False, 4739, False),
        (True, 512, False),
        (True, 9478, False),
    ],
)
def test_gate_up_route_launches_expected_kernel(bundle, rows, u8):
    x = _activation(rows, HIDDEN, seed=rows)
    w = _weight(GATE_UP_N, HIDDEN, seed=7)
    mlp = _gated_mlp(bundle, w)
    got = mlp._gate_up_swiglu(x)
    names = _kernels(lambda: mlp._gate_up_swiglu(x))
    assert _launched(names, U8_KERNEL) == int(u8), names
    assert _launched(names, DEFAULT_GATE_UP_KERNEL) == int(not u8), names
    assert torch.equal(got, ffn_swiglu_cute_module.ffn_swiglu_cute(x, w))


@requires_sm100
def test_to_out_stays_on_quack_with_the_bundle_on():
    """The bundle covers GateUp only; ``to_out`` keeps the default BF16 dispatch."""
    layer = linear_module.Linear(TO_OUT_K, HIDDEN, bias=False, dtype=torch.bfloat16).cuda()
    assert isinstance(layer._strategy, H3Bf16LinearStrategy)
    assert layer._strategy.use_quack_bf16_gemm
    with torch.no_grad():
        layer.weight.copy_(_weight(HIDDEN, TO_OUT_K, seed=1))
    x = _activation(U8_ROWS[0], TO_OUT_K, seed=3).unsqueeze(0)
    with torch.inference_mode():
        got = layer(x)
        names = _kernels(lambda: layer(x))
        expected = torch.ops.trtllm.visual_gen_v2_bf16_gemm_quack(x[0], layer.weight)
    assert _launched(names, QUACK_KERNEL) == 1, names
    assert torch.equal(got[0], expected)
