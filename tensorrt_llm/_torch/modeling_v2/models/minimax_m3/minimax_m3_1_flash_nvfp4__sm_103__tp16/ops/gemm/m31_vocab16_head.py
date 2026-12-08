# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HYBRID_VOCAB16 (the 16-rank decode worker): the BF16 lm_head's TP8 vocab shard computed as two world-16 halves, bit
for bit ``lm_head.apply_linear``.

On the 16-rank worker the two attention groups hold the same TP8 head shard (slice ``r // 2``, ``vocab / 8`` rows) and
compute the same logits, so both ranks of a pair ``(r, r ^ 1)`` stream the whole shard. Here rank ``r`` computes only
half ``r % 2`` of it (rows ``[S h, S (h + 1))`` of the shard, ``S = vocab / 16``: the world-16 vocab shard ``r``) and
the pair exchanges its halves into the TP8 shard every consumer reads (the verify gather, the sharded draft draw, the
Markov chain): half the head bytes per rank per call. The verify rows can skip the pair exchange: their consumer is
the all-gather of the full vocabulary, which here gathers the 16 world-16 shards directly (``verify_logits``,
``allgather_cast`` over the 16 ranks: rank order is vocabulary order), the same fp32 bytes as the TP8 gather.

* The half GEMM is ``trtllm::minimax_m31_fc_shard_gemm`` with the cuBLASLt algo the full shard's ``F.linear`` uses
  (``CFG_BY_ROWS``, as FC_SHARD pins the drafter fc), so every logit is the same sum of the same K-split partials.
* The pair exchange is ``allgather_ll`` over the two ranks (one launch, one NVLink trip of tagged bf16 words) on a
  2-rank group (``pair_mapping``).
* ``PairHalfHead.build`` checks on every rank, before the first use, that the half GEMM and the exchanged shard equal
  ``F.linear`` over the full shard (real-scale and 2^+-12 block-scaled probes, every row count it serves), and every
  one of the 16 ranks takes it only if every rank passed.

The decision per call (``applies``) depends on the head and the row count only: the same on all 16 ranks, which run
the same steps.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm.logger import logger

from .m31_fc_shard import fc_shard_op

# The half GEMM's cuBLASLt algo (ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION,
# STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID) on SM103. torch's F.linear over the full TP8 shard (K = 6144 -> N = vocab
# / 8 = 25008, bf16 in / out, fp32 compute) runs algo 66 with 3 K splits, reduced in the compute type (tile 128x8,
# cluster 2x1x1, at 1, 7 and 8 rows). An algo-66 config with those 3 splits is bitwise to its columns; 2 or 5 splits
# differ. This is cuBLASLt's own pick for the half (N = 12504) at 1..8 rows, bitwise on the real head at every row
# count. The build check rejects it if any half differs.
HEAD_CFG = (66, 10, 3, 2, 0, 1, 35, 0, 3)
CFG_BY_ROWS = {rows: HEAD_CFG for rows in range(1, 9)}
MAX_ROWS = 8  # capacity: fixed: the K7 verify rows at batch 1 (the hybrid serves c1)
PAIR = 2
CHECK = False
CHECK_EVERY = 2000


def pair_mapping(moe_mapping):
    """The 2-rank group ``{r & ~1, r | 1}`` of 16-rank mapping ``moe_mapping``, as a ``Mapping`` with ``tp_size`` 2
    over ``pp_size`` world / 2 pairs: ``tp_rank`` is ``r % 2`` (the half) and the workspace communicator
    (``_get_mnnvl_workspace_comm``, keyed on ``pp_rank``) is the pair. The PP coordinate only indexes the pair."""
    from tensorrt_llm.mapping import Mapping

    world = int(moe_mapping.world_size)
    m = Mapping(
        world_size=world,
        rank=int(moe_mapping.rank),
        gpus_per_node=int(moe_mapping.gpus_per_node),
        tp_size=PAIR,
        pp_size=world // PAIR,
        cp_size=1,
        moe_tp_size=PAIR,
        moe_ep_size=1,
        enable_attention_dp=False,
    )
    r = int(moe_mapping.rank)
    if list(m.tp_group) != [r & ~1, r | 1] or int(m.tp_rank) != r % PAIR:
        raise RuntimeError(
            f"HYBRID_VOCAB16: the pair mapping of rank {r} has TP group {list(m.tp_group)} / rank {m.tp_rank}"
        )
    return m


def probes(rows: int, k: int, device: torch.device):
    """A real-scale and a 2^+-12 block-scaled bf16 probe [rows, k] (128-column blocks), seeded alike on every rank."""
    g = torch.Generator(device="cpu").manual_seed(16 * rows + 141)
    x = torch.randn(rows, k, generator=g)
    yield x.to(torch.bfloat16).to(device)
    e = torch.randint(-12, 13, (rows, (k + 127) // 128), generator=g).float()
    yield (x * torch.pow(2.0, e).repeat_interleave(128, dim=1)[:, :k]).to(torch.bfloat16).to(device)


class PairHalfHead:
    """``__call__(x)`` = ``lm_head.apply_linear(x, None)`` for 1..MAX_ROWS rows: this rank's half GEMM plus the pair
    exchange."""

    def __init__(self, weight: torch.Tensor, half: int, mapping, op) -> None:
        self.weight = weight  # the TP8 shard [vocab / 8, K] (the lm_head's own parameter)
        rows = weight.shape[0] // PAIR
        self.w_half = weight[half * rows : (half + 1) * rows]  # a contiguous row view: no copy
        self.half = half
        self.mapping = mapping
        self._op = op
        self._ll = None
        self._ag16 = None  # the world-16 verify gather's allgather_cast workspace arguments (set_verify_gather)
        self._ag16_rows = ()
        self._logged = False
        self._logged16 = False
        self._chk = None
        self._chk_steps = 0

    @classmethod
    def build(cls, lm_head: torch.nn.Module, facts, agree) -> Optional["PairHalfHead"]:
        """This rank's half head, or None (the stock head stays) with the reason logged. Collective over the 16 ranks:
        every rank calls it at the same point outside capture, and ``agree(local)`` (True only if every rank's
        ``local`` is) decides each step, so all 16 take it or none does."""
        rank = int(facts.rank)
        head, why = cls._check(lm_head, facts)
        if not agree(why is None):
            logger.info(
                f"[M3 dispatch] HYBRID_VOCAB16 not taken on rank {rank}: {why or 'the check failed on another rank'}"
            )
            return None
        if not head._set_exchange(agree):
            logger.info(
                f"[M3 dispatch] HYBRID_VOCAB16 not taken on rank {rank}: the pair exchange did not build"
            )
            return None
        why = head._check_exchanged()
        if not agree(why is None):
            logger.info(
                f"[M3 dispatch] HYBRID_VOCAB16 not taken on rank {rank}: "
                f"{why or 'the exchanged check failed on another rank'}"
            )
            return None
        logger.info(
            f"[M3 prebuild] HYBRID_VOCAB16 set up on rank {rank}/16: head shard {tuple(head.weight.shape)} -> half "
            f"{head.half} {tuple(head.w_half.shape)} + pair exchange with rank {rank ^ 1}, bitwise to the full shard "
            f"at 1..{MAX_ROWS} rows (cuBLASLt algo {list(CFG_BY_ROWS[MAX_ROWS])})"
        )
        return head

    @classmethod
    def _check(cls, lm_head: torch.nn.Module, facts):
        """(head, None) when this rank's pinned half GEMM is bitwise to the matching columns of ``F.linear`` over the
        full shard on every probe, else (None, reason). Rank-local: no collective."""
        op = fc_shard_op()
        if op is None:
            return None, "minimax_m31_fc_shard_gemm is not built"
        w = getattr(lm_head, "weight", None)
        if (
            w is None
            or getattr(lm_head, "bias", None) is not None
            or w.dtype != torch.bfloat16
            or w.dim() != 2
            or not w.is_cuda
            or not w.is_contiguous()
            or w.shape[0] % (PAIR * 8)
            or int(getattr(lm_head, "tp_size", 1)) != 8
        ):
            return (
                None,
                "the head is not a bias-free contiguous bf16 TP8 shard of whole 16-byte vectors per half",
            )
        try:
            head = cls(w, int(facts.half), pair_mapping(facts.moe_mapping), op)
            cols = head.w_half.shape[0]
            lo = head.half * cols
            for rows in range(1, MAX_ROWS + 1):
                for x in probes(rows, w.shape[1], w.device):
                    want = F.linear(x, w)[:, lo : lo + cols]
                    got = op(x, head.w_half, list(CFG_BY_ROWS[rows]))
                    if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
                        return (
                            None,
                            f"the pinned half GEMM differs from the full shard at {rows} rows",
                        )
        except RuntimeError as e:
            return None, f"the half head is rejected ({str(e).splitlines()[0][:200]})"
        torch.cuda.synchronize()
        return head, None

    def _set_exchange(self, agree) -> bool:
        """The pair's ``allgather_ll`` workspace and its 1..MAX_ROWS compiles. Collective over the 16 ranks (the
        workspace communicator is split from the session's), outside capture."""
        from ..comm import allgather_cast as agc
        from ..comm import allgather_ll as agl

        cols = int(self.w_half.shape[0])
        ok = agl.supports(
            torch.empty(1, cols, dtype=torch.bfloat16, device=self.weight.device), PAIR, MAX_ROWS
        )
        if not agree(ok):
            return False
        agl.LAUNCH_PDL = agc.LAUNCH_PDL
        if not agl.precompile(
            self.mapping,
            cols,
            MAX_ROWS,
            tuple(range(1, MAX_ROWS + 1)),
            self.weight.device,
            agree=agree,
        ):
            return False
        self._ll = agl.workspace_args(self.mapping, cols, MAX_ROWS)
        return True

    def _check_exchanged(self) -> Optional[str]:
        """None when ``self(x)`` equals ``F.linear`` over the full shard for every probe and row count (the half GEMM
        and the pair exchange together, on both ranks of the pair), else the reason. Collective over the pair."""
        for rows in range(1, MAX_ROWS + 1):
            for x in probes(rows, self.weight.shape[1], self.weight.device):
                if not torch.equal(
                    self._run(x).view(torch.int16), F.linear(x, self.weight).view(torch.int16)
                ):
                    return f"the exchanged shard differs from the full shard at {rows} rows"
        torch.cuda.synchronize()
        return None

    def set_verify_gather(self, moe_mapping, rows, agree) -> bool:
        """Set up the world-16 verify gather: ``allgather_cast`` over the 16 ranks of ``moe_mapping``, compiled for
        ``rows``. Collective over the 16 ranks, outside capture; all set it up or none (``agree``). The caller checks
        ``verify_logits`` against its TP8 gather before the first use (``drop_verify_gather`` on a mismatch)."""
        from ..comm import allgather_cast as agc

        cols = int(self.w_half.shape[0])
        rows = tuple(r for r in rows if 0 < r <= MAX_ROWS)
        ok = bool(rows) and agc.supports(
            torch.empty(1, cols, dtype=torch.bfloat16, device=self.weight.device),
            int(moe_mapping.tp_size),
        )
        if not agree(ok):
            return False
        if not agc.precompile(moe_mapping, cols, rows, self.weight.device, agree=agree):
            return False
        self._ag16 = agc.workspace_args(moe_mapping, cols)
        self._ag16_rows = rows
        return True

    def drop_verify_gather(self) -> None:
        self._ag16 = None
        self._ag16_rows = ()

    def gathers(self, lm_head: torch.nn.Module, x: torch.Tensor) -> bool:
        """Whether ``verify_logits`` serves ``x``: ``applies`` and a row count the world-16 gather is compiled for."""
        return self._ag16 is not None and self.applies(lm_head, x) and x.shape[0] in self._ag16_rows

    def verify_logits(self, x: torch.Tensor) -> torch.Tensor:
        """fp32 [rows, vocab]: ``torch.cat(all_gather(F.linear(x, weight)), -1).float()`` over the attention group,
        computed as this rank's half GEMM and one gather over the 16 ranks. A 16-rank collective."""
        from ..comm import allgather_cast as agc

        if not self._logged16:
            self._logged16 = True
            logger.info(
                f"[M3 dispatch] HYBRID_VOCAB16 taken: verify logits as half {self.half} + one world-16 gather on rank "
                f"{2 * int(self.mapping.pp_rank) + self.half} ({x.shape[0]} rows, no pair exchange)"
            )
        out = agc.allgather_cast(self._gemm(x), **self._ag16)
        return out

    def applies(self, lm_head: torch.nn.Module, x: torch.Tensor) -> bool:
        """Whether ``x`` is a call this head serves: ``lm_head``'s own weight, bf16 [1..MAX_ROWS, K]. Shapes only."""
        return (
            getattr(lm_head, "weight", None) is self.weight
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and 0 < x.shape[0] <= MAX_ROWS
            and x.shape[1] == self.weight.shape[1]
        )

    def _gemm(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's half: bf16 [rows, vocab / 16] on the pinned algo (a rank-local copy of an input that is not
        16-byte aligned, so no rank declines a call its pair takes)."""
        x = x.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        return self._op(x, self.w_half, list(CFG_BY_ROWS[x.shape[0]]))

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        from ..comm import allgather_ll as agl

        return agl.allgather_ll(self._gemm(x), **self._ll)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """bf16 [rows, vocab / 8]: the TP8 shard's logits, ``F.linear(x, weight)`` bit for bit. A pair collective."""
        if not self._logged:
            self._logged = True
            logger.info(
                f"[M3 dispatch] HYBRID_VOCAB16 taken: lm_head half {self.half} ({self.w_half.shape[0]} rows) + pair "
                f"exchange on rank {2 * int(self.mapping.pp_rank) + self.half} ({x.shape[0]} rows)"
            )
        out = self._run(x)
        return out

    def host_step(self) -> None:
        """Check mode's per-iteration host hook (outside any graph)."""
        if self._chk is not None:
            self._chk_steps += 1
            if self._chk_steps % CHECK_EVERY == 0:
                self.log_check()

    def log_check(self) -> None:
        if self._chk is not None:
            calls, bad = (int(v) for v in self._chk.tolist())
            logger.info(
                f"M3.1 HYBRID_VOCAB16 check: {calls} head calls, {bad} with a logit differing from the stock head on "
                f"rank {2 * int(self.mapping.pp_rank) + self.half}"
            )


__all__ = ["CFG_BY_ROWS", "MAX_ROWS", "PairHalfHead", "pair_mapping", "probes"]
