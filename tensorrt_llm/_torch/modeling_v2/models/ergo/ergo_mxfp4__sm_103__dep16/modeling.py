# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP16 generation and verification on four GB300 trays."""

from __future__ import annotations

from typing import Any

from ..core import ErgoModel, PlainDecodeTarget, PlainPrefillTarget
from ..core import StagedPrefillTarget as PrefillTarget
from ..dp_generation import GenerationDecodeTarget, GenerationWorker


class DecodeTarget(GenerationDecodeTarget):
    """The decode target of the DEP16 generation worker, on this ModelCore's expert kernels."""

    @staticmethod
    def _native_ops() -> Any:
        from . import native_ops

        return native_ops


class ModelingV2ErgoDep16(ErgoModel):
    """Aggregate DEP16 keeps native attention for both types of step."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


class ModelingV2ErgoPagedAttentionDP(GenerationWorker):
    """The DEP16 generation worker."""

    step_targets = (PrefillTarget, DecodeTarget)
