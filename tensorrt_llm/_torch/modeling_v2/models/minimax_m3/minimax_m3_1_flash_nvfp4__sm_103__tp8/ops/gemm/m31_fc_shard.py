# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's fc (GB300 TP8) as a tensor-parallel column shard plus an all-gather, bit for bit the
full fc.

The drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank, so each rank reads the whole
weight. Here each rank computes its H / tp output columns and the ranks all-gather them. Each column is computed by
the family's `minimax_m31_fc_shard_gemm` with the cuBLASLt algo the full fc uses, so every output column is the same
sum of the same K-split partials as in the full GEMM and the gathered result equals `torch.nn.functional.linear(x,
w)`. That algo depends on the GPU (its split count follows the SM count), so `shard_cfgs` takes, per row count up
to `MAX_ROWS`, cuBLASLt's top-ranked config for the full fc (`minimax_m31_fc_heuristic_cfgs`) and requires
cuBLASLt to accept it for the shard (`minimax_m31_fc_cfg_check`). `FcShard.build` returns None, keeping the stock
fc, when the ops are not built, the shape does not apply, or a row count has no such config.

The gather is the multicast `allgather_cast` (bf16 shards -> fp32 rows, one launch) narrowed back to bf16, an exact
round trip; NCCL's all-gather when the multicast workspace is off or fails on any rank. With `set_ll_gather` it is
`allgather_ll`: the bf16 rows directly, each element in a tagged word (one NVLink trip, no
fp32 round trip and no cast launch); the same bits for every non-NaN value (the cast canonicalizes a NaN's payload).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401: registers torch.ops.trtllm.*
from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

MAX_ROWS = 8  # capacity: fixed: the 7-draft-token verify rows at batch 1

_STATE: dict = {}
_OP = "minimax_m31_fc_shard_gemm"


def fc_shard_op():
    """The family's `minimax_m31_fc_shard_gemm` if this build carries it, else None."""
    if "op" not in _STATE:
        _STATE["op"] = getattr(family_ops(), _OP, None)
    return _STATE["op"]


def shard_cfgs(w: torch.Tensor, w_shard: torch.Tensor) -> Optional[Dict[int, List[int]]]:
    """Per row count 1..MAX_ROWS, the cuBLASLt config (ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING,
    CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID) the heuristic ranks first for the full fc `w` on this
    device, or None when the family ops are not built or cuBLASLt declines one for the shard."""
    ops = family_ops()
    heuristic = getattr(ops, "minimax_m31_fc_heuristic_cfgs", None)
    accepts = getattr(ops, "minimax_m31_fc_cfg_check", None)
    if heuristic is None or accepts is None:
        return None
    cfgs = {}
    for rows in range(1, MAX_ROWS + 1):
        cfg = list(heuristic(w, rows, 1))
        if not cfg or not accepts(w_shard, rows, cfg):
            return None
        cfgs[rows] = cfg
    return cfgs


class FcShard:
    """The fc split by output columns over the tensor-parallel group; `__call__(x)` = the full fc's output."""

    def __init__(self, w: torch.Tensor, w_shard: torch.Tensor, mapping, op) -> None:
        self.source = w
        self.w_shard = w_shard
        self.mapping = mapping
        self._op = op
        self._cfgs: Dict[int, List[int]] = {}
        self._logged = False
        self._mc = None  # the multicast gather's workspace arguments (set_multicast_gather)
        self._ll = None  # the tagged-word gather's workspace arguments (set_ll_gather)

    def set_multicast_gather(self, enabled: bool) -> bool:
        """Gather on the multicast allgather_cast kernel (compiled for 1..MAX_ROWS rows here). Collective: every rank
        calls it at the same point, outside capture; every rank ends with the same choice."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        from ..comm import allgather_cast as agc

        comm = _get_mnnvl_workspace_comm(self.mapping)
        cols = int(self.w_shard.shape[0])
        ok = bool(enabled) and agc.supports(
            torch.empty(1, cols, dtype=torch.bfloat16, device=self.w_shard.device),
            int(self.mapping.tp_size),
        )
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            return False
        agree = lambda local: _mnnvl_workspace_all_succeeded(comm, local)  # noqa: E731
        if not agc.precompile(
            self.mapping, cols, tuple(range(1, MAX_ROWS + 1)), self.w_shard.device, agree=agree
        ):
            return False
        self._mc = agc.workspace_args(self.mapping, cols)
        return True

    def set_ll_gather(self, enabled: bool) -> bool:
        """Gather on the tagged-word `allgather_ll` kernel (bf16 out, compiled for 1..MAX_ROWS rows here).
        Collective: every rank calls it at the same point, outside capture, after
        `set_multicast_gather`; every rank ends with the same choice."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        from ....ops.comm import allgather_ll as agl

        comm = _get_mnnvl_workspace_comm(self.mapping)
        cols = int(self.w_shard.shape[0])
        ok = bool(enabled) and agl.supports(
            torch.empty(1, cols, dtype=torch.bfloat16, device=self.w_shard.device),
            int(self.mapping.tp_size),
            MAX_ROWS,
        )
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            return False
        agree = lambda local: _mnnvl_workspace_all_succeeded(comm, local)  # noqa: E731
        if not agl.precompile(
            self.mapping,
            cols,
            MAX_ROWS,
            tuple(range(1, MAX_ROWS + 1)),
            self.w_shard.device,
            agree=agree,
        ):
            return False
        self._ll = agl.workspace_args(self.mapping, cols, MAX_ROWS)
        return True

    @classmethod
    def build(cls, fc: torch.nn.Module, mapping) -> Optional["FcShard"]:
        """This rank's shard of `fc`, or None (the stock fc stays) with the reason logged. Every rank of the
        tensor-parallel group takes the shard only if every rank's check passed, so the ranks agree on whether the fc
        all-gathers (the agreement is one tiny all-gather that every rank issues, whatever its own outcome)."""
        tp, rank = int(mapping.tp_size), int(mapping.tp_rank)
        shard, why = cls._check(fc, tp, rank, mapping)
        if tp >= 2 and torch.cuda.is_available():
            ok = torch.tensor([0 if why else 1], dtype=torch.int32, device="cuda")
            if not bool(allgather(ok, mapping, dim=0).all()):
                why = why or "the shard does not apply on another rank"
        if why:
            logger.info(f"[M3 dispatch] drafter fc column shards not taken on rank {rank}: {why}")
            return None
        logger.info(
            f"[M3 prebuild] drafter fc column shards set up on rank {rank}/{tp}: fc {tuple(shard.source.shape)} -> "
            f"shard {tuple(shard.w_shard.shape)} at 1..{MAX_ROWS} rows"
        )
        return shard

    @classmethod
    def _check(cls, fc: torch.nn.Module, tp: int, rank: int, mapping):
        """(shard, None) when the fc's shape, dtype and the tensor-parallel size fit the shard GEMM and cuBLASLt takes
        the full fc's configs for the shard, else (None, reason)."""
        op = fc_shard_op()
        if op is None:
            return None, f"{_OP} is not built"
        w = getattr(fc, "weight", None)
        if (
            w is None
            or getattr(fc, "bias", None) is not None
            or w.dtype != torch.bfloat16
            or w.dim() != 2
            or not w.is_cuda
            or tp < 2
            or w.shape[0] % tp != 0
        ):
            return None, f"fc shape / dtype / tp do not apply (tp {tp})"
        cols = w.shape[0] // tp
        shard = cls(w, w[rank * cols : (rank + 1) * cols].contiguous(), mapping, op)
        cfgs = shard_cfgs(w, shard.w_shard)
        if cfgs is None:
            return None, "cuBLASLt has no config for the shard that the full fc takes"
        shard._cfgs = cfgs
        return shard, None

    def applies(self, fc: torch.nn.Module, rows: int) -> bool:
        """Whether `fc` is the fc this shard was built from and `rows` is within the served row counts."""
        return getattr(fc, "weight", None) is self.source and 0 < rows <= MAX_ROWS

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's output columns [rows, H / tp] (no collective: safe on a side stream)."""
        if not self._logged:
            self._logged = True
            logger.info(
                f"[M3 dispatch] drafter fc column shards taken: drafter fc as {self.w_shard.shape[0]}-column shards + "
                f"{'multicast' if self._mc is not None else 'NCCL'} all-gather on rank {self.mapping.tp_rank}"
            )
            if self._ll is not None:
                logger.info(
                    "[M3 dispatch] tagged-word gather taken: drafter fc gather as one-trip tagged bf16 words (no fp32 "
                    f"round trip, no cast launch) on rank {self.mapping.tp_rank}"
                )
        return self._op(x.contiguous(), self.w_shard, self._cfgs[x.shape[0]])

    def gather(self, y: torch.Tensor) -> torch.Tensor:
        """The full fc output from every rank's `partial` (the tensor-parallel all-gather, in rank order)."""
        if self._ll is not None:
            from ....ops.comm import allgather_ll as agl

            return agl.allgather_ll(y, **self._ll)
        if self._mc is not None:
            from ..comm import allgather_cast as agc

            return agc.allgather_cast(y, **self._mc).to(y.dtype)
        return allgather(y, self.mapping, dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.gather(self.partial(x))
