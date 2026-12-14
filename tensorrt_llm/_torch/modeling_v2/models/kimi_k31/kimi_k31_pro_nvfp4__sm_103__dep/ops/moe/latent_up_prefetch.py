# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefetch the routed latent up projection after the shared MLP."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class Dep28LatentUpPrefetch(OpWrapper):
    """Warm the BF16 weight in L2 on the caller's stream without changing its storage."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (Cell(why="DEP28 latent up projection", spec=dict(shape=(7168, 3584))),)

    def __call__(self, weight: torch.Tensor) -> None:
        from ...kernels.moe.latent_up_prefetch import prefetch_latent_up

        prefetch_latent_up(weight)

    def reference(self, weight: torch.Tensor) -> None:
        return None

    def is_valid(self, weight: torch.Tensor) -> None:
        assert weight.is_cuda and weight.dtype == torch.bfloat16
        assert weight.shape == (7168, 3584) and weight.is_contiguous()
        assert weight.data_ptr() % 16 == 0


dep28_latent_up_prefetch = Dep28LatentUpPrefetch()
