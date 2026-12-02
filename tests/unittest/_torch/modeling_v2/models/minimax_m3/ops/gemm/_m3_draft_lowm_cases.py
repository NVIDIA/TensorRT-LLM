# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The body of the tests of gemm/m3_draft_lowm (the Eagle3 drafter's BF16 linears on FlashInfer's fixed-tactic low-M
kernels: direct SIMT and split-K tensor-core), for the ModelCores that each own a copy of the entry: each test file
passes its own entry and its ``tactic_for`` in.

Every cell is held to the fp64 reference within the derived band; a strided activation is refused (the kernels read
it as contiguous).
"""

import inspect
import zlib

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

# Element band, in BF16 ulps of the row scale, and the relative RMS (``assert_within_ulp``).
#
# Kernel and reference multiply the same BF16 operands (every product exact in fp32); the kernel sums in fp32 (the
# direct kernel one dot product in K order, the split-K kernel tensor-core blocks and then its split partials), the
# reference in fp64, and both round once to BF16. With w ~ N(0, 1 / K) and x ~ N(0, 1) the outputs are O(1) and the
# fp32 order difference is ~sqrt(K) * 2^-24 of the summed magnitudes, a few 1e-6 at K = 18432: far below half a BF16
# ulp, so the two roundings disagree by at most one ulp of the element -- up to two units of the row scale for an
# element in its row maximum's binade -- and only where the sum sits that close to a rounding boundary, a few in ten
# thousand elements, hence 0.1 ulp RMS. The same derivation as the decode GEMV's band (test_modeling_v2_m3_mx_gemv),
# with no slack under it: a second ulp would mean a wrong sum.
ELEMENT_ULP = 2.0
RMS_ULP = 0.1


def build(n: int, k: int, m: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    return x, w


def _modeling_flags(op) -> tuple:
    """The trailing arguments the ModelCore's modeling passes: every copy whose ``__call__`` takes ``own_splitk`` is
    called with ``own_splitk=True`` (its split-K tactics run the target's own copy of the kernel); a copy without it
    (sm_103 tp8) is called without."""
    return (True,) if "own_splitk" in inspect.signature(type(op).__call__).parameters else ()


def check_certified_cell(op, tactic_for, cell, certifying, *, check_pdl: bool = True) -> None:
    """``certifying``: the test's ``_validating.certifying`` fixture. ``check_pdl``: also launch without PDL and hold
    that output to the reference too (PDL only changes the launch attribute). The op is driven as the modeling calls
    it (``_modeling_flags``)."""
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    x, w = build(n, k, m, seed=zlib.crc32(cell.why.encode()) % 2**31)
    kind, tactic = tactic_for(n, k, m)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    flags = _modeling_flags(op)
    # The target launches with PDL when the environment enables it.
    args = (x, w, out, kind, tactic, True, *flags)
    certifying(op)
    assert op(*args) is out
    ref = op.reference(*args)
    assert out.shape == (m, n) and out.dtype is torch.bfloat16
    assert_within_ulp(out, ref, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)
    if check_pdl:
        # Without PDL (only the launch attribute changes) the output is held to the same reference and band.
        plain = torch.empty_like(out)
        op(x, w, plain, kind, tactic, False, *flags)
        assert_within_ulp(plain, ref, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)


def check_strided_activation_refused(op, tactic_for, n: int, k: int) -> None:
    """A strided x (the first ``k`` columns of a ``2 k`` wide buffer) on an ``n x k`` weight at two rows is refused."""
    x, w = build(n, k, 2, seed=6)
    wide = torch.zeros(2, 2 * k, dtype=torch.bfloat16, device="cuda")
    wide[:, :k] = x
    kind, tactic = tactic_for(n, k, 2)
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(op):
            op(
                wide[:, :k],
                w,
                torch.empty(2, n, dtype=torch.bfloat16, device="cuda"),
                kind,
                tactic,
                False,
            )
