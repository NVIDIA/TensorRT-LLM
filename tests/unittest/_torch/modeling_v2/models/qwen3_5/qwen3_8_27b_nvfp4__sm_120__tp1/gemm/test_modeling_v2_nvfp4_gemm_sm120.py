# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the nvfp4_gemm_sm120 entry.

Each cell twice: the entry's call as a served step makes it (the cached tactic, or
the CUTLASS default on a miss), and every tactic the AutoTuner could pick for that
row count -- each against the reference of the dequantized operands, in the band
`_compare` derives. A row-slice cell (`tune_rows` above its rows) also runs after
tuning the unsliced step, as the final layer of a long prefill does. Beyond the
cells: a cached FlashInfer tactic without FlashInfer, two regression cases (K not a
multiple of 32 on the CUDA-core GEMM; 9-15 rows after cuda_core was tuned for 8),
and the guards.
"""

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.gemm import (  # noqa: E501
    _nvfp4_gemm_runner as nvfp4_runner,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.gemm.nvfp4_gemm_sm120 import (  # noqa: E501
    nvfp4_gemm_sm120 as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../..", ".."]
from _nvfp4_checks import seed_of  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.8-27B sm_120 tp1 entries are certified on sm_120"
)

DEV = "cuda"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Every candidate and the reference multiply the same E2M1 x E4M3-scaled values
    exactly and accumulate in fp32; they differ in summation order (tile shape, split-K
    reduced in fp32), then alpha and one rounding.

    BF16 out: the order moves an output only at a BF16 rounding midpoint, a one-ulp flip
    = 2 units of the row maximum's 2**-8; 4 units element-wise, 2 of relative RMS.

    FP32 out (the lm_head): the order difference itself is visible. Over K = 5120 the
    partial sums reach about sqrt(K) times the output's scale; with fp32 rounding at every
    add (2**-24 relative) in two different orders the expected difference is ~2**-20 of
    the row maximum, ~2**-17 at the maximum over 1.4e7 outputs. The band, 2**-13
    element-wise and 2**-15 relative RMS, leaves 16x on top for tensor-core accumulator
    truncation and is still 2**10 below a single misplaced 16-block.
    """
    assert out.dtype == ref.dtype and out.shape == ref.shape and out.is_contiguous()
    if out.dtype == torch.float32:
        assert_within_ulp(out, ref, element_ulp=2.0**10, rms_ulp=2.0**8, ulp=2.0**-23)
    else:
        assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _operands(n: int, k: int, m: int, seed: int, rows: torch.Tensor | None = None):
    """NVFP4 operands as the target produces them: `fp4_quantize` with swizzled scales,
    global scales 2688 / amax, alpha their product's inverse. ``rows`` overrides the
    activation (to quantize a row slice with the full activation's global scale)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(m, k, generator=g, device=DEV).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=DEV) * k**-0.5).to(torch.bfloat16)
    act_global = (2688.0 / x.abs().amax().float()).reshape(1)
    w_global = (2688.0 / w.abs().amax().float()).reshape(1)
    a = x if rows is None else rows
    act_fp4, act_sf = torch.ops.trtllm.fp4_quantize(a, act_global, 16, False, True)
    weight, weight_sf = torch.ops.trtllm.fp4_quantize(w, w_global, 16, False, True)
    alpha = (1.0 / (act_global * w_global)).reshape(1)
    return [act_fp4, weight, act_sf, weight_sf, alpha], x


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    inputs, _ = _operands(s["n"], s["k"], s["m"], seed_of(cell.why))
    out = op(*inputs, s["out"], s["tune_rows"])
    assert out.shape == (s["m"], s["n"])
    ref = op.reference(*inputs, s["out"], s["tune_rows"])
    _compare(out, ref)

    runner = nvfp4_runner.runner_for(s["out"])
    ran = 0
    for tactic in runner.get_valid_tactics(inputs, None):
        try:
            got = runner(inputs, tactic=tactic)
        except RuntimeError:
            # The AutoTuner skips a tactic that fails to run; so does this sweep.
            torch.cuda.synchronize()
            continue
        _compare(got, ref)
        ran += 1
    assert ran, "no candidate tactic ran"

    if s["tune_rows"] > s["m"]:
        # The final layer of a long prefill step runs only the rows the logits read, with
        # the tactic tuned for the whole step: tune at `tune_rows`, then run the read rows
        # quantized with the whole step's global scale.
        tuner = AutoTuner.get()
        tuner.clear_cache()
        try:
            full, x = _operands(s["n"], s["k"], s["tune_rows"], seed_of(cell.why))
            with autotune():
                op(*full, s["out"], s["tune_rows"])
            rows = x[: s["m"]].contiguous()
            sliced, _ = _operands(s["n"], s["k"], s["tune_rows"], seed_of(cell.why), rows=rows)
            out_rows = op(*sliced, s["out"], s["tune_rows"])
            _compare(out_rows, op.reference(*sliced, s["out"], s["tune_rows"]))
        finally:
            tuner.clear_cache()


def test_cuda_core_refuses_k_not_a_multiple_of_32(monkeypatch) -> None:
    """The cuda-core kernel steps K by 32 with no tail: K=48 is not offered and the native
    op refuses it instead of reading past the row. (cuBLASLt has no heuristic at all for
    this K, so it is left out of the tactic listing here.)"""
    # MV2-EXCEPTION(unit-test): regression test; the CUDA-core GEMM read past the row at K
    # not a multiple of 32 before b15dcd6db (PR 22204 review)
    monkeypatch.setattr(nvfp4_runner, "IS_CUBLASLT_AVAILABLE", False)
    inputs, _ = _operands(256, 48, 4, seed_of("k48"))
    tactics = nvfp4_runner.runner_for(torch.bfloat16).get_valid_tactics(inputs, None)
    assert "cuda_core" not in {t[0] for t in tactics}
    with pytest.raises(RuntimeError, match="unsupported shape"):
        nvfp4_runner.native_ops.cuda_core_nvfp4_gemm(*inputs)


@pytest.mark.parametrize("m", [9, 15])
def test_rows_above_the_cuda_core_cap_never_take_its_cached_tactic(m, monkeypatch) -> None:
    """With cuda_core the only candidate for the 8-row bucket, 9-15 rows (a decode batch
    the default CUDA graphs capture) must not hand more than 8 rows to the cuda-core
    kernel: they match the reference."""
    # MV2-EXCEPTION(unit-test): regression test; 9-15 rows took the 8-row bucket's cached
    # cuda_core tactic and computed wrong before 353864df7 (PR 22204 review)
    n, k = 5120, 17408  # the dense MLP's down_proj
    runner = nvfp4_runner.runner_for(torch.bfloat16)
    cls = type(runner)
    offered = cls.get_valid_tactics

    def cuda_core_alone_at_8_rows(self, inputs, profile, **kwargs):
        tactics = offered(self, inputs, profile, **kwargs)
        if inputs[0].shape[0] <= nvfp4_runner.CUDA_CORE_MAX_M:
            return [t for t in tactics if t[0] == "cuda_core"]
        return tactics

    monkeypatch.setattr(cls, "get_valid_tactics", cuda_core_alone_at_8_rows)
    tuner = AutoTuner.get()
    tuner.clear_cache()
    try:
        tuned, _ = _operands(n, k, 8, seed_of("cuda-core-cap-8"))
        with autotune():
            op(*tuned, torch.bfloat16, 8)
        inputs, _ = _operands(n, k, m, seed_of(f"cuda-core-cap-{m}"))
        out = op(*inputs, torch.bfloat16, m)
        _compare(out, op.reference(*inputs, torch.bfloat16, m))
    finally:
        tuner.clear_cache()


def test_guard_refuses_a_tune_rows_below_the_call() -> None:
    inputs, _ = _operands(5120, 6144, 8, seed=3)
    with validating(op), pytest.raises(AssertionError, match="tune_rows"):
        op(*inputs, torch.bfloat16, 4)


def test_guard_refuses_a_per_token_alpha() -> None:
    inputs, _ = _operands(5120, 6144, 8, seed=4)
    inputs[4] = inputs[4].repeat(8)
    with validating(op), pytest.raises(AssertionError, match="alpha"):
        op(*inputs, torch.bfloat16, 8)
