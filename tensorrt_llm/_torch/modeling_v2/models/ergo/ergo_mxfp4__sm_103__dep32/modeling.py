# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo DEP32 generation and verification on eight GB300 trays: the DEP16 generation worker over 32
ranks, eight routed experts per rank."""

from __future__ import annotations

from typing import Any

from ..core import StagedPrefillTarget as PrefillTarget
from ..dp_generation import GenerationDecodeTarget, GenerationWorker
from ..ops.moe.context_experts import DecodeExperts


class Dep32DecodeExperts(DecodeExperts):
    """The fused decode expert workspace over 32 ranks."""

    ep_size = 32


class Dep32ReplicaExperts(Dep32DecodeExperts):
    """The workspace of the launch with one replica slot per rank: nine slots a rank."""

    replicas = 1


class DecodeTarget(GenerationDecodeTarget):
    """The decode target of the DEP32 generation worker, on this ModelCore's expert kernels."""

    ranks = 32
    expert_plan = Dep32DecodeExperts
    # With eight experts per rank the hottest expert alone loads a rank past the mean, so copies of
    # hot experts pay off here.
    replica_plan = Dep32ReplicaExperts

    @staticmethod
    def _native_ops() -> Any:
        from . import native_ops

        return native_ops


class ModelingV2ErgoPagedAttentionDP(GenerationWorker):
    """The DEP32 generation worker."""

    step_targets = (PrefillTarget, DecodeTarget)
