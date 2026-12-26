# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify GdpDecayBeta against its plain-Torch reference."""

import math
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_decay_beta import (
    gdp_decay_beta,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GdpDecayBeta requires CUDA")


@pytest.mark.parametrize("cell", gdp_decay_beta.CELLS, ids=lambda cell: cell.why)
def test_gdp_decay_beta_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    heads = cell.spec["heads"]
    m = cell.spec["m"]
    clamp = cell.spec["clamp"]
    g_lin_start = cell.spec["g_lin_start"]
    gen = torch.Generator(device="cuda").manual_seed(909 + rows)
    # Exercise strided views matching a split of the fused GDP projection.
    packed = torch.randn(
        (rows, (m + 1) * heads + 16), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    beta = packed[:, : m * heads]
    time = packed[:, m * heads : (m + 1) * heads]
    a_log = torch.randn((heads,), device="cuda", dtype=torch.float32, generator=gen)
    dt_bias = torch.randn((heads,), device="cuda", dtype=torch.float32, generator=gen)
    args = (time, beta, a_log, dt_bias, clamp, m)
    certifying(gdp_decay_beta)
    log_decay, g_lin, beta_out = gdp_decay_beta(*args, g_lin_start=g_lin_start)
    ref_log, ref_lin, ref_beta = gdp_decay_beta.reference(*args, g_lin_start=g_lin_start)
    assert g_lin.shape == (rows - g_lin_start, heads)
    torch.testing.assert_close(log_decay, ref_log, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(g_lin, ref_lin, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(beta_out, ref_beta, rtol=0.015625, atol=0.015625)


# MV2-EXCEPTION(unit-test): regression test for large negative softplus inputs in FP32.
def test_gdp_decay_beta_negative_softplus_tail(certifying: Callable[..., None]) -> None:  # noqa: F811
    """Verify softplus keeps precision for large negative inputs without cancellation."""
    rows, heads, m = 8, 8, 2
    for a_log_val, clamp in ((12.0, 20.0), (20.0, 5.0)):
        time = torch.full((rows, heads), -20.0, device="cuda", dtype=torch.bfloat16)
        beta = torch.zeros((rows, m * heads), device="cuda", dtype=torch.bfloat16)
        a_log = torch.full((heads,), a_log_val, device="cuda", dtype=torch.float32)
        dt_bias = torch.zeros((heads,), device="cuda", dtype=torch.float32)
        args = (time, beta, a_log, dt_bias, clamp, m)
        certifying(gdp_decay_beta)
        log_decay, g_lin, beta_out = gdp_decay_beta(*args)
        ref_log, ref_lin, ref_beta = gdp_decay_beta.reference(*args)
        expected_log = max(-math.exp(a_log_val) * math.log1p(math.exp(-20.0)), -clamp)
        expected_lin = math.exp(expected_log)
        torch.testing.assert_close(
            log_decay, torch.full_like(log_decay, expected_log), rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            g_lin, torch.full_like(g_lin, expected_lin), rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(log_decay, ref_log, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(g_lin, ref_lin, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(beta_out, ref_beta, rtol=0.015625, atol=0.015625)
