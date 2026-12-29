# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One NVRTC kernel template, resolved per architecture before it compiles."""


def arch_source(template: str, sm: int) -> str:
    """`template` for SM version `sm`: a `//@sm103` block's lines up to its `//@else` (or `//@end`) on SM103, the lines
    from `//@else` to `//@end` elsewhere. Marker lines are dropped, so every other line keeps its text and position."""
    lines, keep = [], True
    for line in template.splitlines(keepends=True):
        marker = line.strip()
        if marker == "//@sm103":
            keep = sm == 103
        elif marker == "//@else":
            keep = sm != 103
        elif marker == "//@end":
            keep = True
        elif keep:
            lines.append(line)
    return "".join(lines)
