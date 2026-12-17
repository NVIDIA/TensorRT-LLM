# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.activation.swiglu import swiglu
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ffn_swiglu_cute as ffn_swiglu_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    gate_up_swiglu_sm107 as rubin_gate_up_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    ffn_swiglu as ffn_swiglu_op_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ffn_swiglu import (
    I_DIM,
    K_DIM,
    SM107_MIN_ROWS,
    ffn_swiglu_rubin_cute,
    ffn_swiglu_rubin_shape_ok,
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
def test_rubin_compile_failure_stays_with_the_projection_that_saw_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed SM107 compile keeps only the projection checked at that load off the fused path:
    the device stays eligible, and the next projection compiles again."""
    monkeypatch.setattr(rubin_gate_up_module, "AVAILABLE", True)
    monkeypatch.setattr(ffn_swiglu_op_module, "_is_sm107_device", lambda device=None: True)
    monkeypatch.setattr(ffn_swiglu_op_module, "cute_dsl_target_matches", lambda _: True)
    monkeypatch.setattr(ffn_swiglu_op_module.torch.cuda, "current_device", lambda: 0)
    calls = []

    def get_compiled(device_index):
        calls.append(device_index)
        if len(calls) == 1:
            raise rubin_gate_up_module.COMPILE_ERRORS[-1]("the kernel does not compile")
        return "kernel"

    monkeypatch.setattr(rubin_gate_up_module, "get_compiled", get_compiled)
    proj = SimpleNamespace(
        has_any_quant=False, tp_size=1, has_bias=False, in_features=K_DIM, out_features=2 * I_DIM
    )
    assert not h3_gate_up_swiglu.supports_projection(proj)
    assert ffn_swiglu_op_module.ffn_swiglu_rubin_available()
    assert h3_gate_up_swiglu.supports_projection(proj)
    assert calls == [0, 0]


@pytest.mark.cpu_only
def test_rubin_projection_declines_a_different_cute_dsl_target(monkeypatch) -> None:
    monkeypatch.setattr(rubin_gate_up_module, "AVAILABLE", True)
    monkeypatch.setattr(ffn_swiglu_op_module, "_is_sm107_device", lambda device=None: True)
    monkeypatch.setattr(ffn_swiglu_op_module, "cute_dsl_target_matches", lambda _: False)
    monkeypatch.setattr(
        rubin_gate_up_module, "get_compiled", lambda _: pytest.fail("unexpected compilation")
    )
    proj = SimpleNamespace(
        has_any_quant=False, tp_size=1, has_bias=False, in_features=K_DIM, out_features=2 * I_DIM
    )
    assert not ffn_swiglu_op_module.ffn_swiglu_rubin_available()
    h3_gate_up_swiglu.supports_projection(proj)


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


def _aligned_cpu_bf16(rows: int, cols: int) -> torch.Tensor:
    # The layout checks read shapes, strides and pointers only, never the values.
    raw = torch.empty((rows * cols + 256,), dtype=torch.bfloat16)
    off = ((256 - (raw.data_ptr() % 256)) % 256) // 2
    t = raw[off : off + rows * cols].view(rows, cols)
    assert t.is_contiguous() and t.data_ptr() % 256 == 0
    return t


@pytest.mark.cpu_only
def test_sm107_row_floor_and_layout_contract_cpu():
    """SM107 takes at least SM107_MIN_ROWS rows of the H3 shape in its layout; the rest keep the stock path."""
    w_buf = _aligned_cpu_bf16(2 * I_DIM, K_DIM)
    assert SM107_MIN_ROWS == 16
    for rows in (16, 17, 202):
        assert ffn_swiglu_rubin_shape_ok(_aligned_cpu_bf16(rows, K_DIM), w_buf, check_ptr=True)
    for rows in (1, 2, 8, 15):
        assert not ffn_swiglu_rubin_shape_ok(_aligned_cpu_bf16(rows, K_DIM), w_buf, check_ptr=True)

    x_noncontig = _aligned_cpu_bf16(K_DIM, 16).t()
    assert not ffn_swiglu_rubin_shape_ok(x_noncontig, w_buf, check_ptr=True)

    raw = _aligned_cpu_bf16(16, K_DIM + 1).view(-1)
    x_unaligned = raw[1 : 1 + 16 * K_DIM].view(16, K_DIM)
    assert x_unaligned.is_contiguous() and x_unaligned.data_ptr() % 256 != 0
    assert not ffn_swiglu_rubin_shape_ok(x_unaligned, w_buf, check_ptr=True)
    # Under tracing the pointer is unknown; the custom op checks it again at run time.
    assert ffn_swiglu_rubin_shape_ok(x_unaligned, w_buf, check_ptr=False)

    w_other = _aligned_cpu_bf16(2 * I_DIM, K_DIM - 64)
    assert not ffn_swiglu_rubin_shape_ok(_aligned_cpu_bf16(16, K_DIM - 64), w_other)


# Small, uneven and tile-boundary row counts, the served per-rank DiT rows at U8, U4, U2 and U1, and
# rows past 150,016, the first row a 32-bit output row offset misplaces.
SM107_KERNEL_ROWS = (
    16, 17, 64, 127, 128, 129, 202, 255, 256, 257, 300, 511, 512, 513, 1000, 1023, 1024, 1025,
    2047, 2048, 2049, 4095, 4096, 4097, 4735, 4739, 8191, 8192, 8193, 9470, 9478, 12000,
    18940, 18959, 24576, 37880, 37918, 40000, 150017, 150528,
)  # fmt: skip


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="MiniMax-H3 GateUp+SwiGLU parity requires an SM107 GPU",
)
def test_sm107_kernel_bit_identical_from_the_row_floor_and_stock_below(monkeypatch):
    """On SM107, the kernel runs and matches the stock path bit for bit at and above the floor; below it,
    and for misaligned input, the stock path runs."""
    device = torch.device("cuda")
    assert h3_gate_up_swiglu.available(device)
    proj = SimpleNamespace(
        has_any_quant=False,
        tp_size=1,
        has_bias=False,
        in_features=K_DIM,
        out_features=2 * I_DIM,
        weight=torch.empty((2 * I_DIM, K_DIM), dtype=torch.bfloat16, device=device),
    )
    assert h3_gate_up_swiglu.supports_projection(proj)
    compiled_before = len(rubin_gate_up_module._compiled)
    assert compiled_before >= 1
    # supports_projection compiled the kernel; every call below is a cache hit.
    compiles = 0
    real_compile = rubin_gate_up_module.cute.compile

    def _spy_compile(*args, **kwargs):
        # The stock path's own kernels may compile; count only this kernel.
        nonlocal compiles
        if args and isinstance(args[0], rubin_gate_up_module.GateUpSwiGLUBreuseKernel):
            compiles += 1
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(rubin_gate_up_module.cute, "compile", _spy_compile)

    gate_up_launches = 0
    orig_get_compiled = rubin_gate_up_module.get_compiled

    def _spy_get_compiled(dev_idx):
        fn = orig_get_compiled(dev_idx)

        def _wrapped(*args):
            nonlocal gate_up_launches
            gate_up_launches += 1
            return fn(*args)

        return _wrapped

    monkeypatch.setattr(rubin_gate_up_module, "get_compiled", _spy_get_compiled)

    gen = torch.Generator(device=device).manual_seed(20261210)
    w = (
        torch.randn((2 * I_DIM, K_DIM), dtype=torch.bfloat16, device=device, generator=gen)
        * (K_DIM**-0.5)
    ).contiguous()
    # Zero up rows: these features are +0.0 * silu(gate), so -0.0 wherever the gate is negative.
    signed_zero_features = (0, I_DIM - 1)
    for feature in signed_zero_features:
        w[I_DIM + feature].zero_()
    assert w.data_ptr() % 256 == 0

    x_pool = torch.randn(
        (max(SM107_KERNEL_ROWS) + 16, K_DIM), dtype=torch.bfloat16, device=device, generator=gen
    ).contiguous()
    assert x_pool.data_ptr() % 256 == 0

    with torch.inference_mode():
        for rows in SM107_KERNEL_ROWS:
            x = x_pool[:rows]
            assert h3_gate_up_swiglu.can_use(enabled=True, weight=w, x=x)
            before_calls = gate_up_launches
            actual = h3_gate_up_swiglu(x, w)
            assert gate_up_launches == before_calls + 1, f"no SM107 launch at rows={rows}"
            base = swiglu(F.linear(x, w), None)
            zeros = base[:, signed_zero_features].view(torch.int16)
            assert (zeros == -0x8000).any() and (zeros == 0).any(), f"no signed zero at rows={rows}"
            assert torch.equal(actual.view(torch.int16), base.view(torch.int16)), (
                f"bit mismatch vs the stock path at rows={rows}"
            )
            assert len(rubin_gate_up_module._compiled) == compiled_before

        x_misaligned = x_pool.view(-1)[1 : 1 + 9478 * K_DIM].view(9478, K_DIM)
        assert x_misaligned.is_contiguous() and x_misaligned.data_ptr() % 256 != 0
        for x_stock in (x_pool[:1], x_pool[:8], x_pool[:15], x_misaligned):
            assert not h3_gate_up_swiglu.can_use(enabled=True, weight=w, x=x_stock)
            before_calls = gate_up_launches
            out = ffn_swiglu_rubin_cute(x_stock, w)
            assert gate_up_launches == before_calls
            assert torch.equal(
                out.view(torch.int16), swiglu(F.linear(x_stock, w), None).view(torch.int16)
            )
    assert compiles == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the stock path runs on a CUDA GPU")
def test_sm107_compile_failure_takes_the_stock_path(monkeypatch):
    """A kernel that does not compile leaves each eligible call on the stock path.

    The op keeps no failure state: ``GatedMLP`` asks once at load and keeps the answer. Any CUDA
    GPU stands in for SM107 here, since the kernel is never launched.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(rubin_gate_up_module, "AVAILABLE", True)
    monkeypatch.setattr(ffn_swiglu_op_module, "_is_sm107_device", lambda device=None: True)
    monkeypatch.setattr(ffn_swiglu_op_module, "cute_dsl_target_matches", lambda _: True)
    attempts = []

    def _no_compile(dev_idx):
        attempts.append(dev_idx)
        raise rubin_gate_up_module.COMPILE_ERRORS[-1]("injected compile failure")

    monkeypatch.setattr(rubin_gate_up_module, "get_compiled", _no_compile)
    gen = torch.Generator(device=device).manual_seed(20261214)
    w = (
        torch.randn((2 * I_DIM, K_DIM), dtype=torch.bfloat16, device=device, generator=gen)
        * (K_DIM**-0.5)
    ).contiguous()
    x = torch.randn((SM107_MIN_ROWS, K_DIM), dtype=torch.bfloat16, device=device, generator=gen)
    assert w.data_ptr() % 256 == 0 and x.data_ptr() % 256 == 0
    assert ffn_swiglu_rubin_shape_ok(x, w, check_ptr=True)
    with torch.inference_mode():
        expected = swiglu(F.linear(x, w), None)
        for _ in range(2):
            assert torch.equal(
                ffn_swiglu_rubin_cute(x, w).view(torch.int16), expected.view(torch.int16)
            )
    assert attempts == [device.index, device.index]
