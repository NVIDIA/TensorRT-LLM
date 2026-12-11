# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fakes of the speculative path's native ops: the path runs Triton and existing ops only, so there are none."""


def register(ns: str) -> None:
    """Register nothing: ``spec`` defines no native op of this target."""
    del ns
