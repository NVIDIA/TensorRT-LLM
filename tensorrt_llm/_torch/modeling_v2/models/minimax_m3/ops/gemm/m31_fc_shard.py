# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC_SHARD: the DSpark drafter's fc as a tensor-parallel column shard plus an all-gather, bit for bit the full fc.

The drafter's fc ([M, layers x H] -> [M, H], bf16, no bias) is replicated on every rank, so each rank reads the whole
weight. Here each rank computes its H / tp output columns and the ranks all-gather them. Each column is computed by
``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` with the cuBLASLt algo the full fc uses, so every output column is the
same sum of the same K-split partials as in the full GEMM and the gathered result equals
``torch.nn.functional.linear(x, w)``. That algo depends on the GPU and the cuBLASLt build (GR100 machines differ in the
split count), so the shard picks it per row count on the device (``select_cfg``): the configs cuBLASLt's heuristic
ranks for the full fc (``mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs``), then ``PINNED_CFG``, the first that cuBLASLt
accepts for the shard (``mv2_minimax_m3::minimax_m31_fc_cfg_check``) and whose shard is bitwise to the full fc on every
probe (``probe_inputs``: many real-scale and 2^+-12 block-scaled inputs, so a config with another summation order
cannot pass by chance). ``FcShard.build`` returns None, keeping the stock fc, when the ops are not built, the shape does
not apply, or some row count up to ``MAX_ROWS`` has no such config. The TP2 target's shard uses the same selection.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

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
# Probes of each kind per row count. A config with another K split or reduction order differs from the full fc in
# about 1e-4 of its outputs, so 2 x 32 probes compare about 64 x rows x cols outputs: a wrong config ranked ahead of
# the right one passes with probability about exp(-64 x rows x cols x 1e-4), about 0.7% at 1 row of a TP8 shard (768
# columns). Such a pass changes about 1e-4 of the drafter fc's outputs by one bf16 rounding step, not the served output.
PROBES_PER_KIND = 32

Cfg = tuple[int, ...]

_STATE: dict[str, Callable | None] = {}
_OP = "minimax_m31_fc_shard_gemm"
_HEURISTIC_OP = "minimax_m31_fc_heuristic_cfgs"
_CHECK_OP = "minimax_m31_fc_cfg_check"
_CFG_LEN = len(PINNED_CFG)


def _family_op(name: str) -> Callable | None:
    if name not in _STATE:
        _STATE[name] = getattr(family_ops(), name, None)
    return _STATE[name]


def fc_shard_op() -> Callable | None:
    """``mv2_minimax_m3::minimax_m31_fc_shard_gemm`` if this build carries it, else None."""
    return _family_op(_OP)


def fc_heuristic_op() -> Callable | None:
    """``mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs`` if this build carries it, else None."""
    return _family_op(_HEURISTIC_OP)


def fc_cfg_check_op() -> Callable | None:
    """``mv2_minimax_m3::minimax_m31_fc_cfg_check`` if this build carries it, else None."""
    return _family_op(_CHECK_OP)


def candidate_cfgs(w: torch.Tensor, rows: int) -> list[Cfg]:
    """The configs to try for the full fc ``w`` at ``rows`` rows: cuBLASLt's heuristic ranking, then PINNED_CFG,
    each once."""
    op = fc_heuristic_op()
    flat = list(op(w, rows, HEURISTIC_CANDIDATES)) if op is not None else []
    if len(flat) % _CFG_LEN:
        raise RuntimeError(
            f"{_HEURISTIC_OP} returned {len(flat)} values, not {_CFG_LEN} per config"
        )
    ranked = [tuple(flat[i : i + _CFG_LEN]) for i in range(0, len(flat), _CFG_LEN)]
    return list(dict.fromkeys([*ranked, PINNED_CFG]))


def probe_inputs(rows: int, k: int, device: torch.device) -> list[torch.Tensor]:
    """``PROBES_PER_KIND`` real-scale and as many 2^+-12 block-scaled (128-column blocks) bf16 probes [rows, k],
    seeded by the row count."""
    g = torch.Generator(device="cpu").manual_seed(31 * rows + 7)
    x = torch.randn(PROBES_PER_KIND, rows, k, generator=g)
    e = torch.randint(-12, 13, (PROBES_PER_KIND, rows, (k + 127) // 128), generator=g).float()
    scaled = x * torch.pow(2.0, e).repeat_interleave(128, dim=-1)[..., :k]
    return list(torch.cat([x, scaled]).to(torch.bfloat16).to(device).unbind(0))


def select_cfg(
    op: Callable,
    check: Callable,
    w_shard: torch.Tensor,
    rows: int,
    candidates: Sequence[Cfg],
    probes: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[list[int] | None, int, int]:
    """(config, rejected, differing): the first of ``candidates`` that cuBLASLt accepts for the shard at ``rows`` rows
    (``check``) and whose shard GEMM (``op``) equals the reference on every ``(x, want)`` probe, or None; with the
    number of candidates cuBLASLt declined and of those whose output differed. One host sync per candidate."""
    rejected = differing = 0
    for cand in candidates:
        cfg = list(cand)
        if not check(w_shard, rows, cfg):
            rejected += 1
            continue
        bad = torch.zeros((), dtype=torch.bool, device=w_shard.device)
        for x, want in probes:
            bad |= (op(x, w_shard, cfg) != want).any()
        if not bool(bad):
            return cfg, rejected, differing
        differing += 1
    return None, rejected, differing


def decline_reason(rows: int, rejected: int, differing: int) -> str:
    """Why no config serves ``rows`` rows."""
    return (
        f"no cuBLASLt config makes the shard GEMM equal the full fc at {rows} rows "
        f"({rejected} declined by cuBLASLt, {differing} differ from the full fc)"
    )


def describe_cfgs(cfgs: dict[int, list[int]]) -> str:
    """The chosen config per row count, consecutive row counts with one config merged: ``1-3 [..]; 4-8 [..]``."""
    parts: list[str] = []
    rows = sorted(cfgs)
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i] != rows[i - 1] + 1 or cfgs[rows[i]] != cfgs[rows[start]]:
            span = f"{rows[start]}" if i - 1 == start else f"{rows[start]}-{rows[i - 1]}"
            parts.append(f"{span} rows {cfgs[rows[start]]}")
            start = i
    return "; ".join(parts)


class FcShard:
    """The fc split by output columns over the tensor-parallel group; ``__call__(x)`` = the full fc's output."""

    def __init__(
        self, w: torch.Tensor, w_shard: torch.Tensor, mapping: object, op: Callable
    ) -> None:
        self.source = w
        self.w_shard = w_shard
        self.mapping = mapping
        self._op = op
        self._cfgs: dict[
            int, list[int]
        ] = {}  # rows -> the config the self-check chose at that row count
        self._logged = False
        self._fast_gather: Callable[[torch.Tensor], torch.Tensor | None] | None = None

    @classmethod
    def build(cls, fc: torch.nn.Module, mapping: object) -> FcShard | None:
        """This rank's shard of ``fc``, or None (the stock fc stays) with the reason logged. Every rank of the
        tensor-parallel group takes the shard only if every rank's check passed, so the ranks agree on whether the fc
        all-gathers (the agreement is one tiny all-gather that every rank issues, whatever its own outcome)."""
        tp, rank = int(mapping.tp_size), int(mapping.tp_rank)
        shard, why = cls._check(fc, tp, rank, mapping)
        if tp >= 2 and torch.cuda.is_available():
            # An fc the check refused may have no CUDA weight (or none at all): it still joins the agreement,
            # on the current device, so the collective runs on every rank.
            device = (
                fc.weight.device
                if why is None
                else torch.device("cuda", torch.cuda.current_device())
            )
            if torch.cuda.current_device() != device.index:
                logger.warning(
                    f"[M3 prebuild] FC_SHARD on rank {rank}: current CUDA device {torch.cuda.current_device()} is not "
                    f"the fc's device {device.index}; the agreement all-gather runs on {device.index}"
                )
            # The group's first collective creates its NCCL communicator on the current device.
            with torch.cuda.device(device):
                ok = torch.tensor([0 if why else 1], dtype=torch.int32, device=device)
                if not bool(allgather(ok, mapping, dim=0).all()):
                    why = why or "the check failed on another rank"
        if why:
            logger.info(f"[M3 dispatch] FC_SHARD not taken on rank {rank}: {why}")
            return None
        logger.info(
            f"[M3 prebuild] FC_SHARD set up on rank {rank}/{tp}: fc {tuple(shard.source.shape)} -> shard "
            f"{tuple(shard.w_shard.shape)}, bitwise to the full fc at 1..{MAX_ROWS} rows with cuBLASLt configs "
            f"{describe_cfgs(shard._cfgs)}"
        )
        return shard

    @classmethod
    def _check(
        cls, fc: torch.nn.Module, tp: int, rank: int, mapping: object
    ) -> tuple[FcShard | None, str | None]:
        """(shard, None) when, at every row count up to MAX_ROWS, some candidate config makes this rank's shard GEMM
        bitwise to the full fc on every probe, else (None, reason)."""
        op, check = fc_shard_op(), fc_cfg_check_op()
        if op is None or check is None:
            return None, f"{_OP} / {_CHECK_OP} are not built"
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
            with torch.no_grad():
                for rows in range(1, MAX_ROWS + 1):
                    probes = [
                        (x, F.linear(x, w)[:, rank * cols : (rank + 1) * cols].contiguous())
                        for x in probe_inputs(rows, w.shape[1], w.device)
                    ]
                    cfg, rejected, differing = select_cfg(
                        op, check, shard.w_shard, rows, candidate_cfgs(w, rows), probes
                    )
                    if cfg is None:
                        return None, decline_reason(rows, rejected, differing)
                    shard._cfgs[rows] = cfg
        except RuntimeError as e:
            return None, f"the shard GEMM self-check failed ({e})"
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
                f"[M3 dispatch] FC_SHARD taken: drafter fc as {self.w_shard.shape[0]}-column shards + all-gather on "
                f"rank {self.mapping.tp_rank}"
            )
        return self._op(x.contiguous(), self.w_shard, self._cfgs[x.shape[0]])

    def set_fast_gather(self, fn: Callable[[torch.Tensor], torch.Tensor | None] | None) -> None:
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
