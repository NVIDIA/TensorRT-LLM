# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent coordinate oracle for the first hyper-connection projection's TMA weight tile."""


def source_word(chunk, stream, half, local_row, shared_column):
    """BF16 word index, or None for the eight zero-fill words at the end of each shared row."""
    if not (
        0 <= chunk < 16
        and 0 <= stream < 4
        and half in (0, 1)
        and 0 <= local_row < 24
        and 0 <= shared_column < 1032
    ):
        raise ValueError("outside one descriptor box")
    j, i = divmod(shared_column, 8)
    if j == 128:
        return None
    # Coordinate order: [8,128,8,384]; box [8,129,1,24]. The padding is in dimension 1.
    return i + 8 * (j + 128 * (2 * stream + half + 8 * (24 * chunk + local_row)))


def completion_bytes():
    return 24 * 1032 * 2
