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
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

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
    weight, counter = hc_fma_state(fn, cell.spec["d"], ITERS)
    fma_args = (res, weight, counter, scale, base, *rest)
    release = cell.spec.get("release", False)
    got = hc_coefficients_fma(*fma_args, release_after_wait=release)
    _check_mixes(got, hc_coefficients_fma.reference(*fma_args), cell.spec["n"])
    # the DeepGEMM path of the same boundary: summation order only (the engine measured up to 2.6e-5 relative on the
    # release weights; these random weights and residuals reach 1.7e-4 absolute on a sigmoid output)
    plain = hc_coefficients(res, fn, scale, base, *rest)
    for g, p in zip(got, plain):
        torch.testing.assert_close(g, p, rtol=1e-3, atol=5e-4)
    # the release point changes no bit
    other = hc_coefficients_fma(*fma_args, release_after_wait=not release)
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


def _lagged_inputs(n, d, cell):
    res, fn, scale, base, *rest = _inputs(n, d, cell)
    bw = hc_boundary.prepare_weight(fn)
    state = hc_lagged_coefficients.prepare_state(torch.device(DEV))
    return (res, state, fn, bw, scale, base, *rest)


@pytest.mark.parametrize(
    "cell", hc_lagged_coefficients.CELLS, ids=[c.why[:44] for c in hc_lagged_coefficients.CELLS]
)
def test_lagged_cells(cell, certifying):  # noqa: F811
    certifying(hc_lagged_coefficients)
    args = _lagged_inputs(cell.spec["n"], cell.spec["d"], cell)
    n = cell.spec["n"]
    assert hc_lagged_coefficients.ready(n, cell.spec["d"], ITERS, args[1], args[2]) == (n > 16)
    _check_mixes(hc_lagged_coefficients(*args), hc_lagged_coefficients.reference(*args), n)


@pytest.mark.parametrize("n", [24, 64, 96, 512, 1280])
def test_lagged_against_the_paths_it_replaces(n):
    """Up to 64 rows the two-launch `hc_coefficients`, past them the single-pass `hc_boundary` (mma.sync below 512
    rows, tcgen05 from 512): fp32 summation order only."""
    args = _lagged_inputs(n, 5120, hc_lagged_coefficients.CELLS[0])
    res, state, fn, bw, scale, base, *rest = args
    if n <= 64:
        got = hc_lagged_coefficients(*args)
        plain = hc_coefficients(res, fn, scale, base, *rest)
        tol, comb_tol = dict(rtol=2e-6, atol=1e-6), dict(rtol=1e-5, atol=1e-6)
    else:
        assert hc_lagged_coefficients.ready(n, 5120, ITERS, state, fn)
        assert hc_lagged_coefficients.kernel(n, state) == ("tc" if n >= 512 else "mma")
        got = hc_lagged_coefficients(*args)
        pre_mix = torch.full((n, HC), 0.25, device=DEV)
        norm = torch.ones(res.shape[2], device=DEV).bfloat16()
        plain = hc_boundary(
            None, res, None, None, pre_mix, fn, bw, scale, base, norm, HC, ITERS, EPS, EPS, EPS, 2.0
        )[1:4]
        tol, comb_tol = dict(rtol=5e-5, atol=1e-6), dict(rtol=2e-4, atol=1e-6)
    torch.testing.assert_close(got[0], plain[0], **tol)
    torch.testing.assert_close(got[1], plain[1], **tol)
    torch.testing.assert_close(got[2], plain[2], **comb_tol)


def test_lagged_refuses_rows_past_the_split_boundary():
    ok = _lagged_inputs(48, 5120, hc_lagged_coefficients.CELLS[0])
    hc_lagged_coefficients.is_valid(*ok)
    with pytest.raises(AssertionError, match="split boundary"):
        big = torch.zeros(4097, HC, 5120, device=DEV).bfloat16()
        hc_lagged_coefficients.is_valid(big, *ok[1:])


@_SM103
@pytest.mark.parametrize("deterministic", ["0", "1"], ids=["default", "force-deterministic"])
@pytest.mark.parametrize(
    "cell", hc_split_enabled.CELLS, ids=[c.why[:44] for c in hc_split_enabled.CELLS]
)
def test_split_enabled_cells(cell, deterministic, certifying, monkeypatch):  # noqa: F811
    certifying(hc_split_enabled)
    monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
    s = cell.spec
    mega = s.get("mega_mhc")
    got = hc_split_enabled(s["n"], s["hidden"], s["mult"], mega)
    assert got is hc_split_enabled.reference(s["n"], s["hidden"], s["mult"], mega)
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
