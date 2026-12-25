# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the shared Kimi K3.1 parity helpers that GPU tests gate their kernels with."""

import pytest
import torch

__extra_import_path__ = ["."]
from _k31_utils import mxfp8_dequant_mismatches  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.cpu_only

ROWS, WIDTH = 2, 64
ONE = 127  # the E8M0 byte of scale 2^0


def _tensors():
    codes = torch.full((ROWS, WIDTH), 1.0).to(torch.float8_e4m3fn)
    scales = torch.full((ROWS, WIDTH // 32), ONE, dtype=torch.uint8)
    return codes, scales


def test_a_scale_one_power_of_two_apart_with_halved_codes_matches():
    codes, scales = _tensors()
    half = torch.full((ROWS, WIDTH), 0.5).to(torch.float8_e4m3fn)
    assert mxfp8_dequant_mismatches(half, scales + 1, codes, scales) == 0


def test_a_wrong_value_is_a_mismatch():
    codes, scales = _tensors()
    wrong = torch.full((ROWS, WIDTH), 2.0).to(torch.float8_e4m3fn)
    assert mxfp8_dequant_mismatches(wrong, scales, codes, scales) == ROWS * WIDTH


@pytest.mark.parametrize("what", ["code", "scale"])
def test_a_non_finite_value_is_a_mismatch(what):
    """An E4M3 NaN code costs one element; an E8M0 NaN scale costs its whole group of 32."""
    codes, scales = _tensors()
    got_codes, got_scales = codes.clone(), scales.clone()
    if what == "code":
        got_codes[0, 3] = torch.tensor(float("nan")).to(torch.float8_e4m3fn)
    else:
        got_scales[1, 0] = 255  # E8M0 NaN
    want = 1 if what == "code" else 32
    assert mxfp8_dequant_mismatches(got_codes, got_scales, codes, scales) == want


def test_zeroed_groups_are_not_hidden_by_an_oversized_kernel_scale():
    """The tolerance follows the reference scale alone: a kernel that zeroes a group and reports a far larger
    scale still mismatches on every element of that group."""
    codes, scales = _tensors()
    got_codes = codes.clone()
    got_codes[0, :32] = 0
    got_scales = scales.clone()
    got_scales[0, 0] = ONE + 40
    assert mxfp8_dequant_mismatches(got_codes, got_scales, codes, scales) == 32
