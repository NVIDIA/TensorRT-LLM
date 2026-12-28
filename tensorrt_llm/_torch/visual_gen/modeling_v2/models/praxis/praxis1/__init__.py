# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Functional Praxis-1 target: BF16 on one GPU (SM100 or SM120)."""

from .pipeline import Praxis1Pipeline

__all__ = ["Praxis1Pipeline"]
