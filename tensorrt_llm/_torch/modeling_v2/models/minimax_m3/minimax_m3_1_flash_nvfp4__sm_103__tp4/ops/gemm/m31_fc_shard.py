# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's fc as a tensor-parallel column shard plus an all-gather, bit for bit the full fc. At TP4 a
shard is 1536 of the fc's 6144 output columns.

The drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank, so each rank reads the whole
weight. Here each rank computes its H / tp output columns and the ranks all-gather them. Each column is computed by the
family library's ``minimax_m31_fc_shard_gemm`` with the cuBLASLt algo the full fc uses (``PINNED_CFG``), so every
output column is the same sum of the same K-split partials as in the full GEMM and the gathered result equals
``torch.nn.functional.linear(x, w)``. ``FcShard.build`` checks that on the device before the first use (real-scale and
2^+-12 block-scaled probes, every row count up to ``MAX_ROWS``) and returns None, keeping the stock fc, when the shape
does not apply or any probe differs.

The gather is the tagged-word ``allgather_ll`` (``set_ll_gather``): the bf16 rows directly, each element in a tagged
word (one NVLink trip, no fp32 round trip and no cast launch), every bit pattern kept; the multicast ``allgather_cast``
(bf16 shards -> fp32 rows, narrowed back to bf16, an exact round trip) or NCCL's all-gather when a multicast workspace
fails on any rank.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

# cuBLASLt's algo for the full fc (K = 30720 -> N = 6144, bf16 in / out, fp32 compute) on SM103, the heuristic's pick
# for 1 and 8 rows: ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID,
# INNER_SHAPE_ID, CLUSTER_SHAPE_ID. The build self-check rejects it if the full fc's bits differ.
PINNED_CFG = (66, 10, 11, 2, 0, 1, 35, 0, 3)
MAX_ROWS = (
    8  # capacity: fixed: the 7-draft-token verify rows at batch 1 (wider steps keep the stock fc)
)

_STATE: dict = {}
_OP = "minimax_m31_fc_shard_gemm"


def fc_shard_op():
    """The family library's ``minimax_m31_fc_shard_gemm`` (part of this target's build)."""
    if "op" not in _STATE:
        op = getattr(family_ops(), _OP, None)
        if op is None:
            raise RuntimeError(f"this MiniMax-M3.1 target needs the family library's {_OP} op")
        _STATE["op"] = op
    return _STATE["op"]


def _probes(rows: int, k: int, device: torch.device):
    """A real-scale and a 2^+-12 block-scaled bf16 probe [rows, k] (128-column blocks), seeded."""
    g = torch.Generator(device="cpu").manual_seed(31 * rows + 7)
    x = torch.randn(rows, k, generator=g)
    yield x.to(torch.bfloat16).to(device)
    e = torch.randint(-12, 13, (rows, (k + 127) // 128), generator=g).float()
    yield (x * torch.pow(2.0, e).repeat_interleave(128, dim=1)[:, :k]).to(torch.bfloat16).to(device)


class FcShard:
    """The fc split by output columns over the tensor-parallel group; ``__call__(x)`` = the full fc's output."""

    def __init__(self, w: torch.Tensor, w_shard: torch.Tensor, mapping, op) -> None:
        self.source = w
        self.w_shard = w_shard
        self.mapping = mapping
        self._op = op
        self._cfg = list(PINNED_CFG)
        # rows -> the config its shard GEMM runs (1..MAX_ROWS: PINNED_CFG)
        self._cfgs = {rows: self._cfg for rows in range(1, MAX_ROWS + 1)}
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
            self.mapping, cols, self.row_counts(), self.w_shard.device, agree=agree
        ):
            return False
        self._mc = agc.workspace_args(self.mapping, cols)
        return True

    def set_ll_gather(self, enabled: bool) -> bool:
        """Gather on the tagged-word ``allgather_ll`` kernel (bf16 out, compiled for 1..MAX_ROWS rows here), launched
        as the multicast gathers are. Collective: every rank calls it at the same point, outside capture, after
        ``set_multicast_gather``; every rank ends with the same choice."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        from ..comm import allgather_cast as agc
        from ..comm import allgather_ll as agl

        comm = _get_mnnvl_workspace_comm(self.mapping)
        cols = int(self.w_shard.shape[0])
        ok = bool(enabled) and agl.supports(
            torch.empty(1, cols, dtype=torch.bfloat16, device=self.w_shard.device),
            int(self.mapping.tp_size),
            self.cap_rows(),
        )
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            return False
        agl.LAUNCH_PDL = agc.LAUNCH_PDL
        agree = lambda local: _mnnvl_workspace_all_succeeded(comm, local)  # noqa: E731
        if not agl.precompile(
            self.mapping,
            cols,
            self.cap_rows(),
            self.row_counts(),
            self.w_shard.device,
            agree=agree,
        ):
            return False
        self._ll = agl.workspace_args(self.mapping, cols, self.cap_rows())
        return True

    def row_counts(self) -> tuple:
        """The row counts the shard serves (each checked on the device at build)."""
        return tuple(sorted(self._cfgs))

    def cap_rows(self) -> int:
        """The largest row count the shard serves (the gathers' capacity)."""
        return max(self._cfgs)

    @classmethod
    def build(cls, fc: torch.nn.Module, mapping) -> Optional["FcShard"]:
        """This rank's shard of ``fc``, or None (the stock fc stays) with the reason logged. Every rank of the
        tensor-parallel group takes the shard only if every rank's check passed, so the ranks agree on whether the fc
        all-gathers (the agreement is one tiny all-gather that every rank issues, whatever its own outcome)."""
        tp, rank = int(mapping.tp_size), int(mapping.tp_rank)
        shard, why = cls._check(fc, tp, rank, mapping)
        if tp >= 2 and torch.cuda.is_available():
            ok = torch.tensor([0 if why else 1], dtype=torch.int32, device="cuda")
            flags = allgather(ok, mapping, dim=0).view(tp, -1)
            if not bool(flags[:, 0].all()):
                why = why or "the check failed on another rank"
        if why:
            logger.info(f"[M3 dispatch] drafter fc shard not taken on rank {rank}: {why}")
            return None
        logger.info(
            f"[M3 prebuild] drafter fc shard set up on rank {rank}/{tp}: fc {tuple(shard.source.shape)} -> shard "
            f"{tuple(shard.w_shard.shape)}, bitwise to the full fc at 1..{MAX_ROWS} rows"
        )
        return shard

    @classmethod
    def _check(cls, fc: torch.nn.Module, tp: int, rank: int, mapping):
        """(shard, None) when this rank's pinned shard GEMM is bitwise to the full fc on every probe, else
        (None, reason)."""
        op = fc_shard_op()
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
        try:
            for rows in range(1, MAX_ROWS + 1):
                for x in _probes(rows, w.shape[1], w.device):
                    want = F.linear(x, w)[:, rank * cols : (rank + 1) * cols]
                    if not torch.equal(op(x, shard.w_shard, shard._cfg), want):
                        return (
                            None,
                            f"the pinned shard GEMM differs from the full fc at {rows} rows",
                        )
        except RuntimeError as e:
            return None, f"the pinned cuBLASLt algo is rejected ({e})"
        torch.cuda.synchronize()
        return shard, None

    def applies(self, fc: torch.nn.Module, rows: int) -> bool:
        """Whether ``fc`` is the fc this shard was built from and ``rows`` is one of the checked row counts."""
        return getattr(fc, "weight", None) is self.source and rows in self._cfgs

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's output columns [rows, H / tp] (no collective: safe on a side stream)."""
        if not self._logged:
            self._logged = True
            logger.info(
                f"[M3 dispatch] drafter fc shard taken: drafter fc as {self.w_shard.shape[0]}-column shards + "
                f"{'multicast' if self._mc is not None else 'NCCL'} all-gather on rank {self.mapping.tp_rank}"
            )
            if self._ll is not None:
                logger.info(
                    "[M3 dispatch] drafter fc tagged-word gather taken: one-trip tagged bf16 words (no fp32 round "
                    f"trip, no cast launch) on rank {self.mapping.tp_rank}"
                )
        return self._op(x.contiguous(), self.w_shard, self._cfgs[x.shape[0]])

    def gather(self, y: torch.Tensor) -> torch.Tensor:
        """The full fc output from every rank's ``partial`` (the tensor-parallel all-gather, in rank order)."""
        if self._ll is not None:
            from ..comm import allgather_ll as agl

            return agl.allgather_ll(y, **self._ll)
        if self._mc is not None:
            from ..comm import allgather_cast as agc

            return agc.allgather_cast(y, **self._mc).to(y.dtype)
        return allgather(y, self.mapping, dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.gather(self.partial(x))
