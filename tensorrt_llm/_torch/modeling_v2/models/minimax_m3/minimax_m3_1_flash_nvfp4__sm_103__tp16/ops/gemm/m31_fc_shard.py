# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC_SHARD (GB300 TP8): the DSpark drafter's fc as a tensor-parallel column shard plus an all-gather, bit for bit the
full fc.

The drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank, so each rank reads the whole
weight. Here each rank computes its H / tp output columns and the ranks all-gather them. Each column is computed by
``trtllm::minimax_m31_fc_shard_gemm`` with the cuBLASLt algo the full fc uses (``PINNED_CFG``), so every output column
is the same sum of the same K-split partials as in the full GEMM and the gathered result equals
``torch.nn.functional.linear(x, w)``. ``FcShard.build`` checks that on the device before the first use (real-scale and
2^+-12 block-scaled probes, every row count up to ``MAX_ROWS``) and returns None, keeping the stock fc, when the op is
not built, the shape does not apply, or any probe differs.

The gather is the multicast ``allgather_cast`` (bf16 shards -> fp32 rows, one launch) narrowed back to bf16, an exact
round trip; NCCL's all-gather when the multicast workspace is off or fails on any rank. With ``set_ll_gather``
(DRAFT_PREP_FUSE) it is ``allgather_ll``: the bf16 rows directly, each element in a tagged word (one NVLink trip, no
fp32 round trip and no cast launch); the same bits for every non-NaN value (the cast canonicalizes a NaN's payload).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

# cuBLASLt's algo for the full fc (K = 30720 -> N = 6144, bf16 in / out, fp32 compute) on SM103 (the heuristic's
# pick for 1 and 8 rows): ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION,
# STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID. The build self-check rejects it if the full fc's bits differ.
PINNED_CFG = (66, 10, 11, 2, 0, 1, 35, 0, 3)
MAX_ROWS = 8  # capacity: fixed: the 7-draft-token verify rows at batch 1 (TP8 serves c1 only)

_STATE: dict = {}
_OP = "minimax_m31_fc_shard_gemm"


def fc_shard_op():
    """The family library's ``minimax_m31_fc_shard_gemm`` if this installation carries it, else None."""
    if "op" not in _STATE:
        _STATE["op"] = getattr(family_ops(), _OP, None)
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
        self._logged = False
        self._mc = None  # the multicast gather's workspace arguments (set_multicast_gather)
        self._ll = None  # the tagged-word gather's workspace arguments (set_ll_gather)
        self._ll_split = False  # the tagged-word gather may run as push + collect (set_ll_split)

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
            MAX_ROWS,
        )
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            return False
        agl.LAUNCH_PDL = agc.LAUNCH_PDL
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

    def set_ll_split(self, enabled: bool) -> bool:
        """Let the tagged-word gather run as two launches, ``push`` (finite) then ``collect`` (polls), at MAX_ROWS rows:
        compiled here and checked bitwise against ``allgather_ll``. Collective: every rank calls it at the same point,
        outside capture, after ``set_ll_gather``; every rank ends with the same choice."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        from ..comm import m31_ll_split as lls

        self._ll_split = False
        comm = _get_mnnvl_workspace_comm(self.mapping)
        ok = bool(enabled) and self._ll is not None
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            return False
        agree = lambda local: _mnnvl_workspace_all_succeeded(comm, local)  # noqa: E731
        cols = int(self.w_shard.shape[0])
        if not lls.precompile_and_check(self._ll, cols, (MAX_ROWS,), self.w_shard.device, agree):
            return False
        self._ll_split = True
        return True

    def split_applies(self, rows: int) -> bool:
        """Whether ``push`` / ``collect`` serve ``rows`` rows (compiled and checked by ``set_ll_split``)."""
        return bool(self._ll_split) and self._ll is not None and rows == MAX_ROWS

    def push(self, y: torch.Tensor) -> None:
        """The first half of ``gather(y)``: this rank's columns into every rank's workspace (no poll; safe beside
        kernels that need their CTAs co-resident). ``collect(y)`` must follow on this rank before any other gather."""
        from ..comm import m31_ll_split as lls

        lls.push(y, **self._ll)

    def collect(self, y: torch.Tensor) -> torch.Tensor:
        """``gather(y)``'s bits, after ``push(y)`` on this rank: polls the peers' columns."""
        from ..comm import m31_ll_split as lls

        return lls.collect(y, **self._ll)

    @classmethod
    def build(cls, fc: torch.nn.Module, mapping) -> Optional["FcShard"]:
        """This rank's shard of ``fc``, or None (the stock fc stays) with the reason logged. Every rank of the
        tensor-parallel group takes the shard only if every rank's check passed, so the ranks agree on whether the fc
        all-gathers (the agreement is one tiny all-gather that every rank issues, whatever its own outcome)."""
        tp, rank = int(mapping.tp_size), int(mapping.tp_rank)
        shard, why = cls._check(fc, tp, rank, mapping)
        if tp >= 2 and torch.cuda.is_available():
            ok = torch.tensor([0 if why else 1], dtype=torch.int32, device="cuda")
            if not bool(allgather(ok, mapping, dim=0).all()):
                why = why or "the check failed on another rank"
        if why:
            logger.info(f"[M3 dispatch] FC_SHARD not taken on rank {rank}: {why}")
            return None
        logger.info(
            f"[M3 prebuild] FC_SHARD set up on rank {rank}/{tp}: fc {tuple(shard.source.shape)} -> shard "
            f"{tuple(shard.w_shard.shape)}, bitwise to the full fc at 1..{MAX_ROWS} rows"
        )
        return shard

    @classmethod
    def _check(cls, fc: torch.nn.Module, tp: int, rank: int, mapping):
        """(shard, None) when this rank's pinned shard GEMM is bitwise to the full fc on every probe, else
        (None, reason)."""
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
        """Whether ``fc`` is the fc this shard was built from and ``rows`` is within the checked row counts."""
        return getattr(fc, "weight", None) is self.source and 0 < rows <= MAX_ROWS

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's output columns [rows, H / tp] (no collective: safe on a side stream)."""
        if not self._logged:
            self._logged = True
            logger.info(
                f"[M3 dispatch] FC_SHARD taken: drafter fc as {self.w_shard.shape[0]}-column shards + "
                f"{'multicast' if self._mc is not None else 'NCCL'} all-gather on rank {self.mapping.tp_rank}"
            )
            if self._ll is not None:
                logger.info(
                    "[M3 dispatch] DRAFT_PREP_FUSE taken: drafter fc gather as one-trip tagged bf16 words (no fp32 "
                    f"round trip, no cast launch) on rank {self.mapping.tp_rank}"
                )
        return self._op(x.contiguous(), self.w_shard, self._cfg)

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
