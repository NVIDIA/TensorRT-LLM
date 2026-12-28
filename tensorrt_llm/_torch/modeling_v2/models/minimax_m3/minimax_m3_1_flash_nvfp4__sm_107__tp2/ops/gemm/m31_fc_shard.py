# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC_SHARD16 (TP2): the DSpark drafter's fc as a tensor-parallel column shard plus an all-gather, bit for bit
the full fc, at up to 16 rows (the K7 verify rows of the batch-1 and batch-2 steps).

The family FC_SHARD (``minimax_m3/ops/gemm/m31_fc_shard.py``) with this target's row bound and row-count subsets:
the drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank, so each rank reads the whole
weight. Here each rank computes its H / tp output columns (3072 at TP2) and the ranks all-gather them. Each column is
computed by ``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` with the cuBLASLt algo the full fc uses, so every output
column is the same sum of the same K-split partials as in the full GEMM and the gathered result equals the fc module's
own output. ``FcShard.build`` picks that algo per row count on the device with the family's ``select_cfg`` (cuBLASLt's
heuristic candidates for the full fc, then ``PINNED_CFG``), checked against ``fc(x)`` itself on the family's probes, at
each row count it is asked to serve (the K7 verify rows 8 and 16 in serving, every row count up to ``MAX_ROWS`` by
default): the shard takes only the row counts that found a config on every rank, and returns None, keeping the stock fc,
when the ops are not built, the shape does not apply, or no row count passes. The self-check decides, on every boot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m31_fc_shard import (
    candidate_cfgs,
    decline_reason,
    describe_cfgs,
    fc_cfg_check_op,
    fc_shard_op,
    probe_inputs,
    select_cfg,
)
from tensorrt_llm.logger import logger

MAX_ROWS = (
    16  # capacity: fixed: the K7 verify rows at batches 1 and 2 (wider steps keep the stock fc)
)

_AGREE_DEVICE = "cuda"  # the per-row-count pass mask's all-gather (NCCL)


class FcShard:
    """The fc split by output columns over the tensor-parallel group; ``__call__(x)`` = the full fc's output."""

    def __init__(
        self,
        w: torch.Tensor,
        w_shard: torch.Tensor,
        mapping: object,
        op: Callable,
        rows: Sequence[int] = (),
    ) -> None:
        self.source = w
        self.w_shard = w_shard
        self.mapping = mapping
        self._op = op
        self._cfgs: dict[
            int, list[int]
        ] = {}  # rows -> the config the self-check chose at that row count
        self.rows: tuple[int, ...] = tuple(
            rows
        )  # the row counts the self-check passed on every rank
        self._logged: set[str] = (
            set()
        )  # "captured" / "eager": the engagement lines this rank logged

    @staticmethod
    def _rows(rows: Sequence[int] | None) -> tuple[int, ...]:
        """The row counts to check: ``rows`` within 1..MAX_ROWS (sorted, once each), or every one of them."""
        if rows is None:
            return tuple(range(1, MAX_ROWS + 1))
        return tuple(sorted({int(r) for r in rows if 0 < int(r) <= MAX_ROWS}))

    @classmethod
    def build(
        cls, fc: torch.nn.Module, mapping: object, rows: Sequence[int] | None = None
    ) -> FcShard | None:
        """This rank's shard of ``fc`` for the row counts ``rows`` (default 1..MAX_ROWS) whose self-check passed on
        every rank, or None (the stock fc stays at every row count) with the reason logged. The ranks agree per row
        count with one tiny all-gather of a pass mask that every rank issues whatever its own outcome, so they agree
        on which row counts all-gather."""
        tp, rank = int(mapping.tp_size), int(mapping.tp_rank)
        want = cls._rows(rows)
        shard, why, bad = cls._check(fc, tp, rank, mapping, want)
        ok = [r for r in want if shard is not None and r not in bad]
        if tp >= 2 and torch.cuda.is_available() and want:
            mask = torch.tensor(
                [1 if r in ok else 0 for r in want], dtype=torch.int32, device=_AGREE_DEVICE
            )
            every = allgather(mask, mapping, dim=0).view(tp, len(want)).min(dim=0).values.tolist()
            others = [r for r, e in zip(want, every) if not e and r in ok]
            ok = [r for r, e in zip(want, every) if e]
            for r in others:
                bad[r] = "the check failed on another rank"
        if not ok:
            why = why or (
                "; ".join(f"{r} rows: {bad[r]}" for r in want if r in bad)
                or "no row count to serve"
            )
            logger.info(f"[M3 dispatch] FC_SHARD16 not taken on rank {rank}: {why}")
            return None
        shard.rows = tuple(ok)
        dropped = "".join(f"; {r} rows kept on the full fc: {bad[r]}" for r in want if r in bad)
        logger.info(
            f"[M3 prebuild] FC_SHARD16 set up on rank {rank}/{tp}: fc {tuple(shard.source.shape)} -> shard "
            f"{tuple(shard.w_shard.shape)}, bitwise to the full fc at rows {shard.rows} with cuBLASLt configs "
            f"{describe_cfgs({r: shard._cfgs[r] for r in shard.rows})}{dropped}"
        )
        return shard

    @classmethod
    def _check(
        cls,
        fc: torch.nn.Module,
        tp: int,
        rank: int,
        mapping: object,
        rows: Sequence[int] | None = None,
    ) -> tuple[FcShard | None, str | None, dict[int, str]]:
        """(shard, None, {row count: why}) with the row counts where no candidate config makes the shard equal to
        ``fc(x)``'s columns (the fc module's own output, what the stock projection computes); (None, reason, {}) when
        the shard does not apply at all (no ops, shape / dtype / tp, a cuBLASLt failure). The shard's ``rows`` are
        the passing ones."""
        op, check = fc_shard_op(), fc_cfg_check_op()
        if op is None or check is None:
            return None, "the fc shard ops are not built", {}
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
            return None, f"fc shape / dtype / tp do not apply (tp {tp})", {}
        cols = w.shape[0] // tp
        shard = cls(w, w[rank * cols : (rank + 1) * cols].contiguous(), mapping, op)
        bad: dict[int, str] = {}
        want = cls._rows(rows)
        try:
            with torch.no_grad():
                for m in want:
                    probes = [
                        (x, fc(x)[:, rank * cols : (rank + 1) * cols].contiguous())
                        for x in probe_inputs(m, w.shape[1], w.device)
                    ]
                    cfg, rejected, differing = select_cfg(
                        op, check, shard.w_shard, m, candidate_cfgs(w, m), probes
                    )
                    if cfg is None:
                        bad[m] = decline_reason(m, rejected, differing)
                    else:
                        shard._cfgs[m] = cfg
        except RuntimeError as e:
            return None, f"the shard GEMM self-check failed ({e})", {}
        torch.cuda.synchronize()
        shard.rows = tuple(m for m in want if m not in bad)
        return shard, None, bad

    def applies(self, fc: torch.nn.Module, rows: int) -> bool:
        """Whether ``fc`` is the fc this shard was built from and ``rows`` is one of the row counts it was checked
        bitwise at (on every rank)."""
        return getattr(fc, "weight", None) is self.source and rows in self.rows

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's output columns [rows, H / tp] (no collective: safe on a side stream). The engagement key line
        once per rank at the first call under CUDA-graph capture (the captured path); an eager call logs its own
        line."""
        kind = "captured" if torch.cuda.is_current_stream_capturing() else "eager"
        if kind not in self._logged:
            self._logged.add(kind)
            if kind == "captured":
                logger.info(
                    f"[M3 dispatch] FC_SHARD16 taken: drafter fc as {self.w_shard.shape[0]}-column shards + all-gather "
                    f"({x.shape[0]} rows, under CUDA-graph capture) on rank {self.mapping.tp_rank}"
                )
            else:
                logger.info(
                    f"[M3 sm107 tp2] FC_SHARD16 at an eager step: drafter fc as {self.w_shard.shape[0]}-column shards "
                    f"+ all-gather ({x.shape[0]} rows) on rank {self.mapping.tp_rank}"
                )
        return self._op(x.contiguous(), self.w_shard, self._cfgs[x.shape[0]])

    def gather(self, y: torch.Tensor) -> torch.Tensor:
        """The full fc output from every rank's ``partial`` (the tensor-parallel all-gather, in rank order)."""
        return allgather(y, self.mapping, dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.gather(self.partial(x))
