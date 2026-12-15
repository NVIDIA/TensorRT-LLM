# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ffn_swiglu_cute as ffn_swiglu_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    ffn_swiglu as ffn_swiglu_op_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ffn_swiglu import (
    h3_gate_up_swiglu,
)
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides",
    [
        dict(has_any_quant=True),
        dict(tp_size=2),
        dict(has_bias=True),
        dict(in_features=12, out_features=32),
    ],
)
def test_h3_gate_up_swiglu_guards_reject_ineligible_projection_or_cpu(overrides):
    proj_attrs = dict(
        has_any_quant=False,
        tp_size=1,
        has_bias=False,
        in_features=256,
        out_features=400,
    )
    proj_attrs.update(overrides)
    assert not h3_gate_up_swiglu.supports_projection(SimpleNamespace(**proj_attrs))
    x = torch.empty((4, 256), dtype=torch.bfloat16)
    w = torch.empty((400, 256), dtype=torch.bfloat16)
    assert not h3_gate_up_swiglu.can_use(enabled=True, weight=w, x=x)


@pytest.mark.cpu_only
def test_h3_ffn_swiglu_cute_compile_failure_propagates_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_dev = torch.device("cuda:0")
    x = SimpleNamespace(
        ndim=2,
        shape=(4, ffn_swiglu_cute_module.K_DIM),
        dtype=torch.bfloat16,
        device=cuda_dev,
        is_cuda=True,
    )
    w = SimpleNamespace(
        ndim=2,
        shape=(ffn_swiglu_cute_module.N_DIM, ffn_swiglu_cute_module.K_DIM),
        dtype=torch.bfloat16,
        device=cuda_dev,
        is_cuda=True,
    )

    monkeypatch.setattr(ffn_swiglu_cute_module, "_CUTE_DSL_AVAILABLE", True)
    monkeypatch.setattr(ffn_swiglu_cute_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        ffn_swiglu_cute_module.torch.cuda, "get_device_capability", lambda _dev=None: (10, 0)
    )
    monkeypatch.setattr(
        ffn_swiglu_cute_module,
        "_fallback_gate_up_swiglu",
        lambda *_a, **_kw: pytest.fail("compile failure must not silently fall back"),
    )
    monkeypatch.setattr(ffn_swiglu_cute_module, "_ensure_aligned_contiguous", lambda t: t)
    monkeypatch.setattr(
        ffn_swiglu_cute_module.torch,
        "empty",
        lambda shape, *, dtype, device: torch.zeros(shape, dtype=dtype),
    )

    def _boom(_device: torch.device, _slot_rows: int = 512) -> Callable[..., None]:
        raise RuntimeError("transient compile error")

    # The slot size of a launch comes from the device's SM count; there is no device here.
    monkeypatch.setattr(ffn_swiglu_cute_module, "_device_sms", lambda _device: 148)
    monkeypatch.setattr(ffn_swiglu_cute_module, "_get_compiled", _boom)
    with pytest.raises(RuntimeError, match="transient compile error"):
        ffn_swiglu_cute_module.ffn_swiglu_cute._init_fn(x, w)
    assert ffn_swiglu_cute_module.ffn_swiglu_cute_available(cuda_dev) is True

    compile_calls = 0
    run_calls: list[tuple[int, int]] = []

    def _fake_kernel(_x: object, _w: object, out: torch.Tensor) -> None:
        out.fill_(3.0)
        run_calls.append(tuple(out.shape))

    def _fake_get_compiled(_dev: torch.device, _slot_rows: int = 512) -> Callable[..., None]:
        nonlocal compile_calls
        compile_calls += 1
        return _fake_kernel

    monkeypatch.setattr(ffn_swiglu_cute_module, "_get_compiled", _fake_get_compiled)
    recovered = ffn_swiglu_cute_module.ffn_swiglu_cute._init_fn(x, w)
    assert compile_calls == 1
    assert run_calls == [(4, ffn_swiglu_cute_module.I_DIM)]
    assert torch.equal(
        recovered, torch.full((4, ffn_swiglu_cute_module.I_DIM), 3.0, dtype=torch.bfloat16)
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "rows, wide_waves, narrow_waves, slot_rows",
    [
        # 148 SMs are 37 clusters for 512-row slots and 74 clusters for 256-row slots.
        (1, 2, 1, 256),
        (512, 2, 2, 512),
        # 1,280 rows are 3 slots of 512 (4.54 waves) or 5 of 256 (3.78 waves).
        (1280, 5, 4, 256),
        (1290, 5, 5, 512),
        (8448, 26, 25, 256),
        (40960, 122, 122, 512),
    ],
)
def test_gate_up_slot_rows_take_the_fewer_waves(
    rows: int, wide_waves: int, narrow_waves: int, slot_rows: int
) -> None:
    """On a B200's 148 SMs: 512-row slots unless 256-row slots finish in fewer tile-times."""
    module = ffn_swiglu_cute_module
    assert module._waves(rows, 512, 148) == wide_waves
    assert module._waves(rows, 256, 148) == narrow_waves
    assert module._slot_rows(rows, 148) == slot_rows


@pytest.mark.cpu_only
def test_gate_up_slot_rows_limits() -> None:
    module = ffn_swiglu_cute_module
    limit = module._MAX_ROWS_PER_NARROW_LAUNCH
    assert module._slot_rows(limit - 256, 148) == 256
    # 256-row slots of a longer launch would not fit the grid: 512, though 256 has fewer waves.
    too_long = limit + 3 * 256
    assert module._waves(too_long, 256, 148) < module._waves(too_long, 512, 148)
    assert module._slot_rows(too_long, 148) == 512


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="The MiniMax-H3 FFN SwiGLU CuTe kernel requires SM100",
)
def test_gate_up_keeps_no_slot_size_unless_both_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ffn_swiglu_cute_module
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(module, "_compiled", {})
    kernels: list[object] = []

    def compile_all_but_the_second(*_args: object, **_kwargs: object) -> object:
        kernels.append(object())
        if len(kernels) == 2:
            raise RuntimeError("the second slot size does not compile")
        return kernels[-1]

    monkeypatch.setattr(module.cute, "compile", compile_all_but_the_second)
    with pytest.raises(RuntimeError, match="the second slot size does not compile"):
        module._get_compiled(device, 512)
    assert module._compiled == {}
    assert module._get_compiled(device, 256) is kernels[3]
    assert module._compiled == {(device.index, 512): kernels[2], (device.index, 256): kernels[3]}


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="The MiniMax-H3 FFN SwiGLU CuTe kernel requires SM100",
)
# 4,300 rows end in a 204-row slot of either size: a full 128-row tile and a partial one.
@pytest.mark.parametrize("rows", [1280, 4300])
def test_gate_up_slot_sizes_give_the_same_bits(monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    """On the GPU: the slot size moves tiles between SMs and leaves every output bit alone."""
    module = ffn_swiglu_cute_module
    device_index = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    generator = torch.Generator(device=device).manual_seed(rows)
    x = torch.randn(rows, module.K_DIM, device=device, generator=generator).to(torch.bfloat16)
    weight = (
        torch.randn(module.N_DIM, module.K_DIM, device=device, generator=generator) * 0.02
    ).to(torch.bfloat16)
    by_rule = module.ffn_swiglu_cute(x, weight)
    # A launch leaves both slot sizes compiled, whichever one it ran.
    assert {(device_index, 512), (device_index, 256)} <= module._compiled.keys()
    outputs = {}
    for slot_rows in (512, 256):
        monkeypatch.setattr(module, "_slot_rows", lambda _rows, _sms, slot=slot_rows: slot)
        outputs[slot_rows] = module.ffn_swiglu_cute(x, weight)
    assert module._compiled[(device_index, 256)] is not module._compiled[(device_index, 512)]
    assert torch.isfinite(outputs[512].float()).all()
    assert torch.equal(outputs[256], outputs[512])
    assert torch.equal(by_rule, outputs[512])


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="MiniMax-H3 fused BF16 FFN SwiGLU requires SM100",
)
@pytest.mark.parametrize("cell", h3_gate_up_swiglu.CELLS, ids=lambda cell: cell.why)
def test_h3_gate_up_swiglu_matches_reference(cell, monkeypatch):
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn(
        (spec["tokens"], spec["hidden"]), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    w = (
        torch.randn(
            (2 * spec["intermediate"], spec["hidden"]),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * spec["hidden"] ** -0.5
    )
    cute_calls = 0
    quack_calls = 0
    orig_cute_run = ffn_swiglu_cute_module.run
    orig_quack_fn = ffn_swiglu_op_module.quack_gate_up_swiglu

    def _spy_cute_run(*args, **kwargs):
        nonlocal cute_calls
        result = orig_cute_run(*args, **kwargs)
        cute_calls += 1
        return result

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        result = orig_quack_fn(*args, **kwargs)
        quack_calls += 1
        return result

    monkeypatch.setattr(ffn_swiglu_cute_module, "run", _spy_cute_run)
    monkeypatch.setattr(ffn_swiglu_op_module, "quack_gate_up_swiglu", _spy_quack)
    assert h3_gate_up_swiglu.available(x.device)
    h3_gate_up_swiglu.is_valid(x, w)
    actual = h3_gate_up_swiglu(x, w)
    if ffn_swiglu_cute_module.ffn_swiglu_cute_shape_ok(w.shape, x.shape[-1]):
        assert cute_calls == 1 and quack_calls == 0
    else:
        assert quack_calls == 1 and cute_calls == 0
    expected = h3_gate_up_swiglu.reference(x, w)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
