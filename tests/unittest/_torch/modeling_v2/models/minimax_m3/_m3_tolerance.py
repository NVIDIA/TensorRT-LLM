# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare an op's output with its reference within the tolerance the calling test sets.

Rule 6 of the Modeling V2 rules: each op test compares the op with its ``reference`` over the op's
``CELLS``; the test sets its own tolerance and says in a comment how it was derived (for example the
output dtype's ulp at the output magnitude, or a quantization step). This helper does the comparison
and prints the measured error, one ``M3TOL`` line per call, so a run with ``-rA`` records how far
inside its tolerance every comparison sits on each GPU:

    M3TOL <test id> <what> max_abs=<..> max_rel=<..> atol=<..> rtol=<..> worst=<max_abs / allowed>

``worst`` is the largest ``|got - want| / (atol + rtol * |want|)`` over the elements: below 1 passes.
"""

from __future__ import annotations

import os

import torch


def _measure(
    got: torch.Tensor, want: torch.Tensor, atol: float, rtol: float
) -> tuple[float, float, float]:
    g, w = got.detach().double(), want.detach().double()
    finite = torch.isfinite(g) & torch.isfinite(w)
    if not bool(finite.any()):
        return 0.0, 0.0, 0.0
    g, w = g[finite], w[finite]
    diff = (g - w).abs()
    allowed = atol + rtol * w.abs()
    max_abs = float(diff.max())
    max_rel = float((diff / w.abs().clamp_min(torch.finfo(torch.float32).tiny)).max())
    worst = float((diff / allowed.clamp_min(torch.finfo(torch.float64).tiny)).max())
    return max_abs, max_rel, worst


def assert_close_to_reference(
    got: torch.Tensor,
    want: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    what: str = "out",
    equal_nan: bool = False,
    check_dtype: bool = True,
) -> None:
    """``torch.testing.assert_close(got, want, atol=atol, rtol=rtol)`` that also prints the measured error.

    The caller states ``atol`` / ``rtol`` and derives them in a comment at the call site; nothing here
    widens them. ``what`` names the output in the printed line when a test compares several.
    """
    assert got.shape == want.shape, (
        f"{what}: shape {tuple(got.shape)} != reference {tuple(want.shape)}"
    )
    if got.is_floating_point() or want.is_floating_point():
        max_abs, max_rel, worst = _measure(got, want, atol, rtol)
    else:
        diff = (got.long() - want.long()).abs()
        max_abs = float(diff.max()) if diff.numel() else 0.0
        max_rel, worst = 0.0, (max_abs / atol if atol else float(max_abs > 0))
    test = os.environ.get("PYTEST_CURRENT_TEST", "?").split(" (")[0]
    print(
        f"M3TOL {test} {what} max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"atol={atol:.3e} rtol={rtol:.3e} worst={worst:.3f}"
    )
    torch.testing.assert_close(
        got,
        want,
        atol=atol,
        rtol=rtol,
        equal_nan=equal_nan,
        check_dtype=check_dtype,
        msg=lambda m: f"{what}: {m}",
    )
