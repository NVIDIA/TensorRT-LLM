# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for the TP4 persistent NVFP4 decode MoE pipeline (5 <= M <= 24)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_persistent_decode import (
    ML4PersistentDecodeWorkspace as ML4PersistentDecodeWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._ml4_persistent_decode import (
    build_persistent_tp4_workspace as build_persistent_tp4_workspace,
)

_HIDDEN = 6144
_NUM_EXPERTS = 128
_TOP_K = 4
MIN_ROWS = 5
MAX_ROWS = 24
_ML4_TP4 = dict(world_size=4, hidden=_HIDDEN, num_experts=_NUM_EXPERTS, topk=_TOP_K, inter=1536)


class PersistentTp4MoeOp(OpWrapper):
    """Run TP4 router+quant, persistent NVFP4 MoE, shared add, Lamport AR, and RMSNorm."""

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="lower bound of TP4 persistent MoE envelope (above 4-token ml4_moe_engine cap)",
            spec=dict(**_ML4_TP4, rows=5),
        ),
        Cell(
            why="C2 DSpark verify batch (8 tokens, n_max=16)",
            spec=dict(**_ML4_TP4, rows=8),
        ),
        Cell(
            why="C4 DSpark verify batch (16 tokens, n_max=16)",
            spec=dict(**_ML4_TP4, rows=16),
        ),
        Cell(
            why="upper bound of TP4 persistent MoE envelope (24 tokens, n_max=32)",
            spec=dict(**_ML4_TP4, rows=24),
        ),
    )

    def __call__(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        *,
        spare_sms: int = 8,
        shared_ready_event: torch.cuda.Event | None = None,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        return workspace.run_tp4(
            o,
            router_rm,
            gscale,
            w31,
            w31_sf,
            w2,
            w2_sf,
            scale_c,
            alpha1,
            alpha2,
            shared,
            residual,
            norm_w,
            out,
            spare_sms=spare_sms,
            shared_ready_event=shared_ready_event,
            shared_stream=shared_stream,
        )

    def is_valid(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        *,
        spare_sms: int = 8,
        shared_ready_event: torch.cuda.Event | None = None,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> bool:
        del w31_sf, w2_sf, spare_sms, shared_ready_event, shared_stream
        if workspace is None or workspace.world != 4 or workspace.num_local != _NUM_EXPERTS:
            return False
        for t in (o, router_rm, shared, residual, norm_w, out):
            if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
                return False
            if not t.is_contiguous():
                return False
        if o.dim() != 2 or o.shape[1] != _HIDDEN or not 1 <= o.shape[0] <= workspace.max_m:
            return False
        if router_rm.shape != (_NUM_EXPERTS, _HIDDEN):
            return False
        if shared.shape != o.shape or residual.shape != o.shape or out.shape != o.shape:
            return False
        if norm_w.shape != (_HIDDEN,):
            return False
        if gscale.dtype != torch.float32 or gscale.numel() < 1 or not gscale.is_cuda:
            return False
        for s in (scale_c, alpha1, alpha2):
            if s.dtype != torch.float32 or s.shape != (_NUM_EXPERTS,) or not s.is_cuda:
                return False
        return w31.is_cuda and w2.is_cuda

    def reference(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        workspace: ML4PersistentDecodeWorkspace,
        *,
        spare_sms: int = 8,
        shared_ready_event: torch.cuda.Event | None = None,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "the 4-GPU unit test computes the reference from FP4 MoE runner partials and all-reduce"
        )


persistent_tp4_moe_op = PersistentTp4MoeOp()
