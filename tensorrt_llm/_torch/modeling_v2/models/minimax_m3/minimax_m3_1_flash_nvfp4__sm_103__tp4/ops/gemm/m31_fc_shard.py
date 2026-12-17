# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's fc as a tensor-parallel column shard plus an all-gather, bit for bit the full fc (GB300 TP4).

The drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank. Here each rank computes its
H / tp output columns (1536 of 6144 at TP4) and the ranks all-gather them. The family op `minimax_m31_fc_shard_gemm`
(a cuBLASLt matmul on a given config) runs each row count on the first config cuBLASLt's heuristic picks for the full
fc (`minimax_m31_fc_heuristic_cfgs`), so every output column is the same sum of the same K-split partials as in the
full GEMM and the gathered result equals `torch.nn.functional.linear(x, w)`. The configs are read once, at
construction; a row count whose config cuBLASLt rejects for the shard (`minimax_m31_fc_cfg_check`) keeps the stock fc.
The query depends only on the GPU, the cuBLASLt version and the shapes, so every rank serves the same rows.

The gather is `allgather_ll` (each bf16 element in a tagged word: one NVLink trip, every bit pattern kept), or the NCCL
all-gather when its workspace or compile fails on any rank.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm import allgather_ll as _agl
from tensorrt_llm.logger import logger

# The row counts the shard may take: the verify rows of one request at draft length 7 and below, and the verify block
# of two requests.
SERVED_ROWS = tuple(range(1, 9)) + (16,)

_OP = "minimax_m31_fc_shard_gemm"


def fc_shard_op():
    """The family's `minimax_m31_fc_shard_gemm` if this build carries it, else None."""
    return getattr(family_ops(), _OP, None)


def shard_configs(w: torch.Tensor, w_shard: torch.Tensor) -> dict:
    """{rows: cuBLASLt config} for each `SERVED_ROWS` count: the heuristic's first config for the full fc `w`, where
    cuBLASLt accepts it for the shard `w_shard`; row counts without one are left out."""
    ops = family_ops()
    cfgs = {}
    for rows in SERVED_ROWS:
        ranked = list(ops.minimax_m31_fc_heuristic_cfgs(w, rows, 1))
        if len(ranked) >= 9 and ops.minimax_m31_fc_cfg_check(w_shard, rows, ranked[:9]):
            cfgs[rows] = ranked[:9]
    return cfgs


class FcShard:
    """The fc split by output columns over the tensor-parallel group; `__call__(x)` = the full fc's output."""

    def __init__(self, w: torch.Tensor, w_shard: torch.Tensor, mapping, op) -> None:
        self.source = w
        self.w_shard = w_shard
        self.mapping = mapping
        self._op = op
        self._ll = None  # The tagged-word gather's workspace arguments (set_ll_gather).
        self._cfgs = shard_configs(w, w_shard)
        self.rows = tuple(sorted(self._cfgs))
        self._row_set = frozenset(self.rows)
        self.cap_rows = max(self.rows, default=0)

    def set_ll_gather(self) -> bool:
        """Gather on the tagged-word `allgather_ll` kernel, compiled for every row count the shard takes.

        Collective: every rank calls it at the same point, outside capture, and every rank ends with the same choice.
        """
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        comm = _get_mnnvl_workspace_comm(self.mapping)
        cols = int(self.w_shard.shape[0])
        ok = _agl.supports(
            torch.empty(1, cols, dtype=torch.bfloat16, device=self.w_shard.device),
            int(self.mapping.tp_size),
            self.cap_rows,
        )
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            return False

        def agree(local: bool) -> bool:
            return _mnnvl_workspace_all_succeeded(comm, local)

        if not _agl.precompile(
            self.mapping, cols, self.cap_rows, self.rows, self.w_shard.device, agree=agree
        ):
            return False
        self._ll = _agl.workspace_args(self.mapping, cols, self.cap_rows)
        return True

    @classmethod
    def build(cls, fc: torch.nn.Module, mapping) -> Optional["FcShard"]:
        """This rank's shard of `fc`, or None (the stock fc stays) with the reason logged.

        Decided by the build, the fc's shape and cuBLASLt's heuristic alone, so the same on every rank.
        """
        tp, rank = int(mapping.tp_size), int(mapping.tp_rank)
        op = fc_shard_op()
        w = getattr(fc, "weight", None)
        why = None
        if op is None:
            why = f"{_OP} is not built"
        elif (
            w is None
            or getattr(fc, "bias", None) is not None
            or w.dtype != torch.bfloat16
            or w.dim() != 2
            or not w.is_cuda
            or tp < 2
            or w.shape[0] % tp != 0
        ):
            why = f"fc shape / dtype / tp do not apply (tp {tp})"
        if why is not None:
            logger.info(f"[M3 prebuild] drafter fc column shards declined on rank {rank}: {why}")
            return None
        cols = w.shape[0] // tp
        shard = cls(w, w[rank * cols : (rank + 1) * cols].contiguous(), mapping, op)
        missing = sorted(set(SERVED_ROWS) - set(shard.rows))
        if missing:
            logger.info(
                f"[M3 prebuild] drafter fc column shards: no cuBLASLt config for {missing} rows; "
                "the stock fc runs there"
            )
        if not shard.rows:
            return None
        return shard

    def row_counts(self) -> tuple:
        """The row counts the shard serves."""
        return tuple(self.rows)

    def applies(self, fc: torch.nn.Module, rows: int) -> bool:
        """Whether `fc` is the fc this shard was built from and `rows` is one of the shard's row counts."""
        return getattr(fc, "weight", None) is self.source and rows in self._row_set

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's output columns [rows, H / tp] (no collective: safe on a side stream)."""
        return self._op(x.contiguous(), self.w_shard, self._cfgs[int(x.shape[0])])

    def gather(self, y: torch.Tensor) -> torch.Tensor:
        """The full fc output from every rank's `partial` (the tensor-parallel all-gather, in rank order)."""
        if self._ll is not None:
            return _agl.allgather_ll(y, **self._ll)
        return allgather(y, self.mapping, dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.gather(self.partial(x))
