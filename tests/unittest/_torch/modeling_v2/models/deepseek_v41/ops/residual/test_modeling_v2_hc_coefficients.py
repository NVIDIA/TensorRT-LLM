# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the coefficient-only Hyper-Connections entries and the low-M trunk helpers.

* `hc_coefficients` (the mixes of a boundary alone), `hc_coefficients_fma` (MMA or FMA for up to 8
  rows) and `hc_lagged_coefficients` (one-launch coefficients of an attention-DP split boundary) against the float64
  `hc_mixes` reference. Band: as `hc_pre_mapping`'s mixes, including the engine's TF32 split-K tactic the autotuner may
  pick (`post`/`pre` rtol 1e-4 + atol 1e-3, `comb` rtol 1e-3 + atol 5e-3).
* `hc_lagged_coefficients` against the paths the targets ran before: up to 64 rows (small-batch kernel, exact fp32
  products) the two-launch `hc_coefficients`, fp32 summation order only (`pre`/`post` 2e-6 relative + 1e-6, `comb`
  1e-5 relative + 1e-6); past 64 rows (mma.sync, tcgen05) the single-pass `hc_boundary` of the same residual and
  TF32-split weight, fp32 summation order only (measured `pre`/`post` 1.4e-5 relative at most; gated at 5e-5 + 1e-6,
  `comb` at 2e-4 + 1e-6).
* `hc_lowm.py`: the split-path predicate and the Lamport workspace decision against their restated rules, and the
  un-finalized MoE combine against a float64 reference (fp32 sum of at most top_k + 1 terms, one bf16 rounding).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.distributed.ops import AllReduceStrategy
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_boundary import hc_boundary
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_coefficients import (
    hc_coefficients,
    hc_coefficients_fma,
    hc_fma_state,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lagged_coefficients import (  # noqa: E501
    hc_lagged_coefficients,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_lowm import (  # noqa: E501
    hc_lamport_workspace,
    hc_split_enabled,
    moe_unfinalized,
    moe_unfinalized_finalize,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="the mHC kernels are Blackwell (sm_10x) kernels",
)
_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 (GB300)",
)

EPS, ITERS, HC = 1e-6, 20, 4


def _inputs(n, d, cell):
    gen = gen_for(cell)
    res = torch.randn(n, HC, d, generator=gen, device=DEV).bfloat16()
    fn = torch.randn(24, HC * d, generator=gen, device=DEV) * (2.0 / (HC * d) ** 0.5)
    scale = torch.tensor([0.5, 0.5, 0.5], device=DEV)
    base = torch.randn(24, generator=gen, device=DEV) * 0.1
    return res, fn, scale, base, HC, ITERS, EPS, EPS, 2.0


def _check_mixes(got, ref, n):
    assert [t.shape for t in got] == [(n, 4), (n, 4), (n, 4, 4)] and all(
        t.dtype == torch.float32 for t in got
    )
    torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(got[1], ref[1], rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(got[2], ref[2], rtol=1e-3, atol=5e-3)


@pytest.mark.parametrize(
    "cell", hc_coefficients.CELLS, ids=[c.why[:44] for c in hc_coefficients.CELLS]
)
def test_coefficients_cells(cell, certifying):  # noqa: F811
    certifying(hc_coefficients)
    args = _inputs(cell.spec["n"], cell.spec["d"], cell)
    _check_mixes(hc_coefficients(*args), hc_coefficients.reference(*args), cell.spec["n"])


@pytest.mark.parametrize(
    "cell", hc_coefficients_fma.CELLS, ids=[c.why[:44] for c in hc_coefficients_fma.CELLS]
)
def test_fma_cells(cell, certifying):  # noqa: F811
    certifying(hc_coefficients_fma)
    res, fn, scale, base, *rest = _inputs(cell.spec["n"], cell.spec["d"], cell)
    carveout, fp32 = cell.spec.get("carveout"), cell.spec.get("fp32_weight", False)
    weight, counter = hc_fma_state(
        fn, cell.spec["d"], ITERS, tf32_weight=not fp32, smem_carveout=carveout
    )
    fma_args = (res, weight, counter, scale, base, *rest)
    release = cell.spec.get("release", False)
    tf32 = not fp32
    got = hc_coefficients_fma(
        *fma_args, release_after_wait=release, smem_carveout=carveout, tf32_weight=tf32
    )
    ref = hc_coefficients_fma.reference(*fma_args, tf32_weight=tf32)
    if fp32:
        assert torch.equal(weight, fn), "the FP32 form reads the checkpoint's weight as it is"
        # the FP32 mixer: as close to the float64 reference as an FP32 mixer, the summation order only
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    else:
        _check_mixes(got, ref, cell.spec["n"])
        # the DeepGEMM path of the same boundary: summation order only (the engine measured up to 2.6e-5 relative on
        # the release weights; these random weights and residuals reach 1.7e-4 absolute on a sigmoid output)
        plain = hc_coefficients(res, fn, scale, base, *rest)
        for g, p in zip(got, plain):
            torch.testing.assert_close(g, p, rtol=1e-3, atol=5e-4)
    # the release point changes no bit
    other = hc_coefficients_fma(
        *fma_args, release_after_wait=not release, smem_carveout=carveout, tf32_weight=tf32
    )
    for g, o in zip(got, other):
        assert torch.equal(g, o)


@_SM103
def test_tf32_requires_prepared_weight() -> None:
    res, fn, scale, base, *rest = _inputs(6, 5120, hc_coefficients_fma.CELLS[0])
    counter = torch.zeros(1, dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError, match="TF32-rounded"):
        hc_coefficients_fma.is_valid(res, fn, counter, scale, base, *rest)


@_SM103
@pytest.mark.parametrize("rows,tf32", [(6, True), (6, False), (8, False)])
def test_coefficient_pdl_wait(tmp_path: Path, rows: int, tf32: bool) -> None:
    """Check the generated code because graph replay alone cannot detect a hoisted load."""
    from _sass_pdl import pre_wait_violations

    env = dict(
        os.environ,
        CUTE_DSL_KEEP="ptx,cubin,sass",
        CUTE_DSL_DUMP_DIR=str(tmp_path),
        CUTE_DSL_CACHE_DIR=str(tmp_path / "cache"),
        CUTE_DSL_DISABLE_FILE_CACHING="1",
        TRTLLM_ENABLE_PDL="1",
    )
    code = f"""
from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_fma as fma
import torch
fma._compile({rows}, 5120, 20, torch.cuda.current_device(), {tf32})
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=1800)
    (sass,) = tmp_path.glob("*.sass")
    (ptx,) = tmp_path.glob("*.ptx")
    assert not pre_wait_violations(sass.read_text(), ptx.read_text())
    assert "griddepcontrol.launch_dependents" in ptx.read_text()
    assert ("mma.sync.aligned.m16n8k8" in ptx.read_text()) == tf32


def test_fma_refuses_more_than_eight_rows():
    """The kernel holds at most 8 rows; a ninth would not be computed."""
    res, fn, scale, base, *rest = _inputs(8, 5120, hc_coefficients_fma.CELLS[0])
    weight, counter = hc_fma_state(fn, 5120, ITERS)
    hc_coefficients_fma.is_valid(res, weight, counter, scale, base, *rest)
    nine = torch.zeros(9, 4, 5120, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(AssertionError, match="1..8 rows"):
        hc_coefficients_fma.is_valid(nine, weight, counter, scale, base, *rest)


def _lagged_inputs(n, d, cell, mma_max_rows=1023):
    res, fn, scale, base, *rest = _inputs(n, d, cell)
    bw = hc_boundary.prepare_weight(fn)
    state = hc_lagged_coefficients.prepare_state(torch.device(DEV), mma_max_rows)
    return (res, state, fn, bw, scale, base, *rest)


@pytest.mark.parametrize(
    "cell", hc_lagged_coefficients.CELLS, ids=[c.why[:44] for c in hc_lagged_coefficients.CELLS]
)
def test_lagged_cells(cell, certifying):  # noqa: F811
    s = cell.spec
    if s.get("exact_split") and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 multiplies the stored FP32 mixer as its exact three-part split")
    certifying(hc_lagged_coefficients)
    args = _lagged_inputs(s["n"], s["d"], cell, s.get("mma_max_rows", 1023))
    n = s["n"]
    assert hc_lagged_coefficients.ready(n, s["d"], ITERS, args[1], args[2]) == (n > 16)
    got = hc_lagged_coefficients(*args)
    ref = hc_lagged_coefficients.reference(*args)
    _check_mixes(got, ref, n)
    if not s.get("exact_split"):
        return
    # the exact split is closer to the float64 reference than the TF32 copy the other devices multiply
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_coefficient_tc as tc

    res, state, fn, bw, scale, base, *rest = args
    tf32 = tc.mhc_coefficients_tc(
        res, mhc_boundary.prepare_coefficient_weight(fn), scale, base, EPS, EPS, EPS, 2.0, ITERS,
        state.tc_counters,
    )  # fmt: skip

    def error(out):
        return sum((o.reshape(r.shape).double() - r.double()).norm() for o, r in zip(out, ref))

    assert error(got) < error(tf32)


@pytest.mark.parametrize("mma_max_rows", [1023, 959], ids=["attn-entry", "ffn-entry-megamoe"])
@pytest.mark.parametrize("n", [24, 64, 96, 255, 512, 1020, 1280])
def test_lagged_against_the_paths_it_replaces(n, mma_max_rows):
    """Up to 64 rows the two-launch `hc_coefficients`, past them `hc_boundary`: fp32 summation order only."""
    args = _lagged_inputs(n, 5120, hc_lagged_coefficients.CELLS[0], mma_max_rows)
    res, state, fn, bw, scale, base, *rest = args
    if n <= 64:
        got = hc_lagged_coefficients(*args)
        plain = hc_coefficients(res, fn, scale, base, *rest)
        tol, comb_tol = dict(rtol=2e-6, atol=1e-6), dict(rtol=1e-5, atol=1e-6)
    else:
        assert hc_lagged_coefficients.ready(n, 5120, ITERS, state, fn)
        sm107 = torch.cuda.get_device_capability() == (10, 7)
        mma = n < 512 or (sm107 and n <= mma_max_rows)
        got = hc_lagged_coefficients(*args)
        if sm107 and not mma:
            # the exact split of the stored mixer, not the TF32 one (the `exact_split` cells)
            _check_mixes(got, hc_lagged_coefficients.reference(*args), n)
            return
        pre_mix = torch.full((n, HC), 0.25, device=DEV)
        norm = torch.ones(res.shape[2], device=DEV).bfloat16()
        plain = hc_boundary(
            None, res, None, None, pre_mix, fn, bw, scale, base, norm, HC, ITERS, EPS, EPS, EPS, 2.0
        )[1:4]
        tol, comb_tol = dict(rtol=5e-5, atol=1e-6), dict(rtol=2e-4, atol=1e-6)
        if sm107 and mma and n in (255, 512, 1020):
            for a, b in zip(got, plain):
                assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    torch.testing.assert_close(got[0], plain[0], **tol)
    torch.testing.assert_close(got[1], plain[1], **tol)
    torch.testing.assert_close(got[2], plain[2], **comb_tol)


def test_lagged_refuses_rows_past_the_split_boundary():
    ok = _lagged_inputs(48, 5120, hc_lagged_coefficients.CELLS[0])
    hc_lagged_coefficients.is_valid(*ok)
    with pytest.raises(AssertionError, match="split boundary"):
        big = torch.zeros(4097, HC, 5120, device=DEV).bfloat16()
        hc_lagged_coefficients.is_valid(big, *ok[1:])


@pytest.mark.parametrize("deterministic", ["0", "1"], ids=["default", "force-deterministic"])
@pytest.mark.parametrize(
    "cell", hc_split_enabled.CELLS, ids=[c.why[:44] for c in hc_split_enabled.CELLS]
)
def test_split_enabled_cells(cell, deterministic, certifying, monkeypatch):  # noqa: F811
    certifying(hc_split_enabled)
    monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
    s = cell.spec
    mega, sm107 = s.get("mega_mhc"), s.get("sm107_max_rows", 0)
    got = hc_split_enabled(s["n"], s["hidden"], s["mult"], mega, sm107)
    assert got is hc_split_enabled.reference(s["n"], s["hidden"], s["mult"], mega, sm107)
    if deterministic == "1":
        assert got is False  # stock keeps every boundary on mhc_fused_hc's pinned tactic


@_SM103
@pytest.mark.parametrize(
    "cell", hc_lamport_workspace.CELLS, ids=[c.why[:44] for c in hc_lamport_workspace.CELLS]
)
def test_lamport_workspace_cells(cell, certifying):  # noqa: F811
    certifying(hc_lamport_workspace)
    s = cell.spec
    mapping = Mapping(world_size=s["tp"], tp_size=s["tp"], rank=0, enable_attention_dp=s["adp"])
    strategy = getattr(AllReduceStrategy, s["strategy"])
    got = hc_lamport_workspace(mapping, strategy)
    want = hc_lamport_workspace.reference(mapping, strategy)
    kind = None if got is None else ("mnnvl" if getattr(got, "mnnvl", False) else "ipc")
    assert kind == want


def _parts(spec, cell):
    gen = gen_for(cell)
    m, k, h = spec["m"], spec["k"], spec["h"]
    rows = m * k // 2 + 3
    fc2 = torch.randn(rows, h, generator=gen, device=DEV).bfloat16()
    perm = torch.randint(-1, rows, (m, k), generator=gen, device=DEV, dtype=torch.int32)
    if spec.get("none"):
        perm.fill_(-1)
    scales = torch.rand(m, k, generator=gen, device=DEV)
    shared = torch.randn(m, h, generator=gen, device=DEV).bfloat16()
    return moe_unfinalized(shared, fc2, scales, perm)


@_SM103
@pytest.mark.parametrize(
    "cell", moe_unfinalized_finalize.CELLS, ids=[c.why[:44] for c in moe_unfinalized_finalize.CELLS]
)
def test_finalize_cells(cell, certifying):  # noqa: F811
    certifying(moe_unfinalized_finalize)
    parts = _parts(cell.spec, cell)
    got = moe_unfinalized_finalize(parts)
    assert got.dtype == torch.bfloat16 and got.shape == parts.shared.shape
    assert_within_ulp(got, moe_unfinalized_finalize.reference(parts), element_ulp=2.0, rms_ulp=0.2)
    if cell.spec.get("none"):
        assert torch.equal(got, parts.shared)


@_SM103
def test_finalize_refuses_scales_narrower_than_the_picks():
    """One scale column for two picks would be broadcast, weighting both picks by the first one's scale."""
    parts = _parts(dict(m=2, k=2, h=64), type("C", (), {"why": "rejections"})())
    moe_unfinalized_finalize.is_valid(parts)
    bad = moe_unfinalized(parts.shared, parts.fc2, parts.scales[:, :1], parts.perm)
    with pytest.raises(AssertionError):
        moe_unfinalized_finalize.is_valid(bad)
