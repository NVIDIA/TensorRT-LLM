# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable FP8 U1 execution choices, consumed by family-level routing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fp8U1Config:
    attention_backend: str = "CUDNN"
    scale_mode: str = "qkstatic"
    ulysses_size: int = 1
    hidden_size: int = 5376
    attention_width: int = 7168
    intermediate_size: int = 14336
    pdl: bool = True


CONFIG = Fp8U1Config()
