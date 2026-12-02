# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC_SHARD: the DSpark drafter's fc as a tensor-parallel column shard plus an all-gather, bit for bit the full fc.

The drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank, so each rank reads the whole
weight. Here each rank computes its H / tp output columns and the ranks all-gather them. Each column is computed by
``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` with the cuBLASLt algo the full fc uses, so every output column is the
same sum of the same K-split partials as in the full GEMM and the gathered result equals
``torch.nn.functional.linear(x, w)``. That algo depends on the GPU and the cuBLASLt build (GR100 machines differ in the
split count), so ``FcShard.build`` picks it per row count on the device: the configs cuBLASLt's heuristic ranks for the
full fc (``mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs``), then ``PINNED_CFG``, the first whose shard is bitwise to
``F.linear`` on every probe (real-scale and 2^+-12 block-scaled). It returns None, keeping the stock fc, when the op is
not built, the shape does not apply, or some row count up to ``MAX_ROWS`` has no such config.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

# A cuBLASLt algo for the full fc (K = 30720 -> N = 6144, bf16 in / out, fp32 compute), tried after the heuristic's
# candidates: ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID,
# CLUSTER_SHAPE_ID. The build self-check rejects it where the full fc takes a different one.
PINNED_CFG = (66, 393, 22, 2, 0, 1, 35, 0, 3)
MAX_ROWS = 8  # capacity: fixed: the verify rows of one request at draft length 7
HEURISTIC_CANDIDATES = 16  # the heuristic's top configs tried per row count before PINNED_CFG

_STATE: dict = {}
_OP = "minimax_m31_fc_shard_gemm"
_HEURISTIC_OP = "minimax_m31_fc_heuristic_cfgs"
_CFG_LEN = len(PINNED_CFG)


def fc_shard_op():
    """``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` if this build carries it, else None."""
    if "op" not in _STATE:
        _STATE["op"] = getattr(family_ops(), _OP, None)
    return _STATE["op"]


def fc_heuristic_op():
    """``mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs`` if this build carries it, else None."""
    if "heuristic" not in _STATE:
        _STATE["heuristic"] = getattr(family_ops(), _HEURISTIC_OP, None)
    return _STATE["heuristic"]


def candidate_cfgs(w: torch.Tensor, rows: int) -> List[Tuple[int, ...]]:
    """The configs to try for the full fc ``w`` at ``rows`` rows: cuBLASLt's heuristic ranking, then PINNED_CFG,
    each once."""
    out: List[Tuple[int, ...]] = []
    op = fc_heuristic_op()
    if op is not None:
        flat = list(op(w, rows, HEURISTIC_CANDIDATES))
        out = [tuple(flat[i : i + _CFG_LEN]) for i in range(0, len(flat) - _CFG_LEN + 1, _CFG_LEN)]
    if PINNED_CFG not in out:
        out.append(PINNED_CFG)
    return list(dict.fromkeys(out))


def _is_cfg_rejection(e: RuntimeError) -> bool:
    """Whether ``e`` is the shard op declining a config (cuBLASLt's AlgoCheck or the workspace bound), as opposed to a
    device or allocation failure, which declines the shard outright."""
    return not isinstance(e, torch.OutOfMemoryError) and f"{_OP}: config rejected:" in str(e)


def _probes(rows: int, k: int, device: torch.device) -> Iterator[torch.Tensor]:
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
        self._cfgs: Dict[
            int, List[int]
        ] = {}  # rows -> the config the self-check chose at that row count
        self._logged = False
        self._fast_gather = None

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
        """(shard, None) when, at every row count up to MAX_ROWS, some candidate config makes this rank's shard GEMM
        bitwise to the full fc on every probe, else (None, reason)."""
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
                probes = [
                    (x, F.linear(x, w)[:, rank * cols : (rank + 1) * cols])
                    for x in _probes(rows, w.shape[1], w.device)
                ]
                cfg = shard._select(rows, candidate_cfgs(w, rows), probes)
                if cfg is None:
                    return (
                        None,
                        f"no cuBLASLt config makes the shard GEMM equal the full fc at {rows} rows",
                    )
                shard._cfgs[rows] = cfg
        except RuntimeError as e:
            return None, f"the shard GEMM self-check failed ({e})"
        torch.cuda.synchronize()
        return shard, None

    def _select(self, rows: int, candidates, probes) -> Optional[List[int]]:
        """The first of ``candidates`` whose shard GEMM equals the full fc's columns on every probe, or None. A config
        the op declines is skipped; any other error propagates."""
        for cand in candidates:
            cfg = list(cand)
            try:
                if all(torch.equal(self._op(x, self.w_shard, cfg), want) for x, want in probes):
                    return cfg
            except RuntimeError as e:
                if not _is_cfg_rejection(e):
                    raise
        return None

    def applies(self, fc: torch.nn.Module, rows: int) -> bool:
        """Whether ``fc`` is the fc this shard was built from and ``rows`` is within the checked row counts."""
        return getattr(fc, "weight", None) is self.source and 0 < rows <= MAX_ROWS

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's output columns [rows, H / tp] (no collective: safe on a side stream)."""
        if not self._logged:
            self._logged = True
            logger.info(
                f"[M3 dispatch] FC_SHARD taken: drafter fc as {self.w_shard.shape[0]}-column shards + all-gather on "
                f"rank {self.mapping.tp_rank}"
            )
        return self._op(x.contiguous(), self.w_shard, self._cfgs[x.shape[0]])

    def set_fast_gather(self, fn) -> None:
        """The tp8 target's FOLD_F7: ``fn(y)`` gathers ``partial``'s output in one launch, or returns None (the NCCL
        all-gather runs); None uninstalls it. Without one (the tp4 target), ``gather`` is the NCCL all-gather."""
        self._fast_gather = fn

    def gather(self, y: torch.Tensor) -> torch.Tensor:
        """The full fc output from every rank's ``partial`` (the tensor-parallel all-gather, in rank order)."""
        if self._fast_gather is not None:
            out = self._fast_gather(y)
            if out is not None:
                return out
        return allgather(y, self.mapping, dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.gather(self.partial(x))
