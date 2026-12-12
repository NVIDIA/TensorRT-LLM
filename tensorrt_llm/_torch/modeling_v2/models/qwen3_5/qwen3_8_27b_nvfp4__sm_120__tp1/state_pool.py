# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage geometry for the target's int16 row codes and fp32 row scales."""

Q8_STATE_ENCODING = "gdn_int16_row_codes_fp32_scales"


def q8_state_rows(v: int, k: int) -> int:
    """K-byte rows per head: int16 codes followed by one fp32 scale per value row."""
    assert (v * 4) % k == 0, f"V={v} fp32 scales must fill whole K={k} rows"
    return 2 * v + (v * 4) // k


def q8_state_shape(v: int, k: int) -> tuple[int, int]:
    """Per-head byte dimensions consumed by the target's quantized recurrent kernels."""
    return (q8_state_rows(v, k), k)
