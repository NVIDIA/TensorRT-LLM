# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLMOpBackend.fp4_quantize`` hands large bf16 inputs to FlashInfer's NVFP4 kernel byte for byte."""

import sys
import types

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe import moe_op_backend


def _fp4_available():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@pytest.fixture(autouse=True)
def _fresh_recipe_check():
    moe_op_backend.flashinfer_fp4_recipe_is_native.cache_clear()
    yield
    moe_op_backend.flashinfer_fp4_recipe_is_native.cache_clear()


def _opted_in(monkeypatch, min_rows):
    """A backend opted in to the FlashInfer route from ``min_rows`` rows."""
    monkeypatch.setattr(moe_op_backend, "_FLASHINFER_FP4_QUANTIZE", True)
    monkeypatch.setattr(moe_op_backend, "_FLASHINFER_FP4_QUANTIZE_MIN_ROWS", min_rows)
    monkeypatch.setattr(moe_op_backend, "_FLASHINFER_FP4_BROKEN", False)
    backend = moe_op_backend.TRTLLMOpBackend()
    assert backend.enable_flashinfer_fp4_quantize()
    return backend


def _fake_flashinfer(monkeypatch, fp4_quantize, env_vars=()):
    fp4_quantization = types.ModuleType("flashinfer.quantization.fp4_quantization")
    fp4_quantization.NVFP4_QUANT_ENV_VARS = env_vars
    quantization = types.ModuleType("flashinfer.quantization")
    quantization.fp4_quantization = fp4_quantization
    flashinfer = types.ModuleType("flashinfer")
    flashinfer.quantization = quantization
    flashinfer.fp4_quantize = fp4_quantize
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.quantization", quantization)
    monkeypatch.setitem(sys.modules, "flashinfer.quantization.fp4_quantization", fp4_quantization)


def _trtllm_spy(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.ops.trtllm,
        "fp4_quantize",
        lambda *a: calls.append(1) or (None, None),
        raising=False,
    )
    return calls


@pytest.mark.skipif(not _fp4_available(), reason="needs an SM100+ GPU")
@pytest.mark.parametrize("rows, hidden", [(4095, 6144), (4096, 8192)])
def test_large_inputs_quantize_byte_equal_to_the_trtllm_op(monkeypatch, rows, hidden):
    swizzled = True
    backend = _opted_in(monkeypatch, 4096)
    flashinfer = pytest.importorskip("flashinfer")
    real = flashinfer.fp4_quantize
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(flashinfer, "fp4_quantize", spy)
    gen = torch.Generator(device="cuda").manual_seed(rows + hidden)
    x = (torch.randn(rows, hidden, generator=gen, device="cuda") * 3).to(torch.bfloat16)
    gs = torch.tensor([448.0 * 6.0 / float(x.abs().max())], device="cuda")
    q, sf = backend.fp4_quantize(x, gs, 16, False, swizzled)
    # The 4096-row case runs FlashInfer, the 4095-row case the TRT op.
    assert bool(calls) == (rows >= 4096)
    q_ref, sf_ref = torch.ops.trtllm.fp4_quantize(x, gs, 16, False, swizzled)
    assert (q.dtype, q.shape, sf.dtype, sf.shape) == (
        q_ref.dtype,
        q_ref.shape,
        sf_ref.dtype,
        sf_ref.shape,
    )
    assert torch.equal(q, q_ref) and torch.equal(sf, sf_ref)


def _broken(*args, **kwargs):
    raise RuntimeError("JIT build failed")


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["not_opted_in", "recipe_knob", "failing_call"])
def test_the_trtllm_op_runs_unless_flashinfer_gives_the_same_bits(monkeypatch, case):
    """Off unless the backend opts in; a FlashInfer NVFP4 recipe knob changes the quantized bits; a failing call (JIT
    build) falls back for good."""
    flashinfer_calls = []
    if case == "failing_call":
        _fake_flashinfer(monkeypatch, _broken)
    else:
        knobs = ("FLASHINFER_NVFP4_4OVER6",) if case == "recipe_knob" else ()
        _fake_flashinfer(monkeypatch, lambda *a, **k: flashinfer_calls.append(1), env_vars=knobs)
        monkeypatch.setenv("FLASHINFER_NVFP4_4OVER6", "1")
    trtllm_calls = _trtllm_spy(monkeypatch)
    backend = _opted_in(monkeypatch, 1)
    if case == "not_opted_in":
        backend = moe_op_backend.TRTLLMOpBackend()
        assert backend.flashinfer_fp4_quantize_min_rows is None
    backend.fp4_quantize(torch.zeros(4, 64, dtype=torch.bfloat16), torch.ones(1), 16, False, True)
    assert flashinfer_calls == [] and trtllm_calls == [1]
    assert moe_op_backend._FLASHINFER_FP4_BROKEN is (case == "failing_call")
