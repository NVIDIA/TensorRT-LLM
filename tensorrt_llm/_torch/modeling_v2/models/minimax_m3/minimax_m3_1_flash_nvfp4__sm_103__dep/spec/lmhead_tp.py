# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode LM head split over the vocabulary across the 4 ranks of a node, bit for bit the replicated head.

Under attention DP every rank streams the whole replicated bf16 head [V, K] for its own few rows, twice per DSpark step
(the target verify head and the drafter head). Here the 4 ranks of a node split the vocabulary. Inside a captured decode
CUDA graph each rank:

1. pushes its m rows into slot r of every group peer's symmetric row buffer (one Triton kernel, NVLink stores);
2. waits on a device barrier (all 4m rows have landed everywhere);
3. multiplies the 4m rows by its contiguous vocab shard W[j*V/4:(j+1)*V/4] with cuBLAS into its symmetric staging
   buffer (bf16 out, one K chain per output: element for element the replicated GEMM, checked per row count at setup);
4. waits on a device barrier (every shard is ready);
5. pulls its own rows' 4 logit shards from the peers' staging buffers into fp32 [m, V] logits (one Triton kernel).

No third barrier is needed: a peer's next push into this rank's row buffer comes after barrier 4 (this rank's GEMM has
read it), and this rank's next GEMM into its staging buffer comes after the next barrier 2 (every peer's pull of it has
finished).

Rank uniformity: the path runs only while a decode graph is captured (decode-only metadata). Attention-DP decode graphs
are rank-uniform: the graph runner all-gathers the batch size and pads every rank to the maximum, so the 4 ranks replay
graphs with the same row counts and the same barriers. Eager steps keep the replicated head. Every decision taken at
capture depends only on rank-uniform inputs (row count, dtypes, the all-reduced table of verified row counts). The
setup (node groups, symmetric buffers, the per-row-count bitwise check and an eager self-test of the whole path on the
real weight, all agreed over WORLD) runs once, collectively, in the first CUDA-graph warmup forward, which every rank
reaches in lockstep.

Requires torch.distributed (initialized by the MegaMoE backend), 4 ranks per node, a bf16 unquantized unsharded head
with V % 4 == 0, and sm_100 / sm_103; otherwise the setup declines on every rank (logged) and nothing changes.
The exchange buffers hold 4 x `max_rows` rows; `max_rows` comes from the deployment's decode step
(`limits.lmhead_tp_max_rows`).
"""

from __future__ import annotations

import hashlib
import importlib
import socket
import time
from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

from ..limits import FUSED_LMHEAD_MAX_ROWS, LMHEAD_TP_RANKS, LMHEAD_TP_TIMEOUT_MS
from . import tail_kernels as _tk

TP = LMHEAD_TP_RANKS
_PUSH_BLOCK = 4096
_BM, _BN = 8, 1024
_TAG = "[M3.1 sm103 DEP] LMHEAD_TP"


@triton.jit
def _push_kernel(src, d0, d1, d2, d3, n, off, BLOCK: tl.constexpr):
    # d_j[off:off + n] = src[0:n] (flat bf16 rows) for the 4 group ranks' row buffers; program_id(1) = j.
    pid = tl.program_id(0)
    j = tl.program_id(1)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    msk = o < n
    v = tl.load(src + o, mask=msk)
    if j == 0:
        tl.store(d0 + off + o, v, mask=msk)
    elif j == 1:
        tl.store(d1 + off + o, v, mask=msk)
    elif j == 2:
        tl.store(d2 + off + o, v, mask=msk)
    else:
        tl.store(d3 + off + o, v, mask=msk)


@triton.jit(do_not_specialize=["row0", "MR"])
def _pull_kernel(
    s0, s1, s2, s3, out, row0, MR, VS, s_stride, o_stride, BM: tl.constexpr, BN: tl.constexpr
):
    # out[m, j*VS + c] = float(s_j[row0 + m, c]) for this rank's MR rows; grid (cdiv(VS, BN), 4, cdiv(MR, BM)).
    pc = tl.program_id(0)
    j = tl.program_id(1)
    pm = tl.program_id(2)
    om = pm * BM + tl.arange(0, BM)
    oc = pc * BN + tl.arange(0, BN)
    msk = (om[:, None] < MR) & (oc[None, :] < VS)
    idx = (row0 + om)[:, None] * s_stride + oc[None, :]
    if j == 0:
        v = tl.load(s0 + idx, mask=msk)
    elif j == 1:
        v = tl.load(s1 + idx, mask=msk)
    elif j == 2:
        v = tl.load(s2 + idx, mask=msk)
    else:
        v = tl.load(s3 + idx, mask=msk)
    tl.store(out + om[:, None] * o_stride + (j * VS + oc)[None, :], v.to(tl.float32), mask=msk)


def round_rows(max_rows: int) -> int:
    """The exchange rows per rank for a decode step of `max_rows` rows: a multiple of 8, at least 8."""
    return max(8, (int(max_rows) + 7) // 8 * 8)


class _State:
    """The node group's buffers and the setup's verdicts, once the collective setup succeeded."""

    rank: int
    group: List[int]
    me: int
    V: int
    K: int
    Vs: int
    w_ptr: int
    ws: torch.Tensor
    xs: torch.Tensor
    st: torch.Tensor
    hx: object
    hs: object
    px: List[torch.Tensor]
    ps: List[torch.Tensor]
    ok: List[bool]


class _Partials:
    """The symmetric int64 key buffers of the target verify argmax, one per rank of the node group."""

    width: int
    buf: torch.Tensor
    h: object
    peers: List[torch.Tensor]


class NodeVocabHead:
    """The vocab-parallel decode head of one process (both the target and the drafter head call it)."""

    def __init__(self, max_rows: int, with_partials: bool):
        self.mcap = round_rows(max_rows)
        self.with_partials = with_partials
        self.state: Optional[_State] = None
        self.partials: Optional[_Partials] = None
        self.setup_done = False
        self._logged: set = set()

    # ------------------------------------------------------------------------------------------------------------------
    # Setup (collective over WORLD, in the first eager decode-graph warmup call)
    # ------------------------------------------------------------------------------------------------------------------

    def _local_reason(self, lm_head) -> str:
        """'' when this rank can take part; otherwise why not (rank-local facts, agreed over WORLD afterwards)."""
        w = getattr(lm_head, "weight", None)
        if not isinstance(w, torch.Tensor) or not w.is_cuda or w.dim() != 2:
            return "no 2-D CUDA weight"
        if w.dtype != torch.bfloat16 or w.stride(1) != 1 or w.stride(0) != w.shape[1]:
            return f"weight {w.dtype} strides {tuple(w.stride())} (needs contiguous bf16)"
        if getattr(lm_head, "bias", None) is not None or getattr(lm_head, "has_any_quant", False):
            return "bias or quantized head"
        if getattr(lm_head, "padding_size", 0) != 0 or getattr(lm_head, "tp_size", 1) != 1:
            return "padded or already tensor-parallel head"
        if w.shape[0] % TP != 0 or w.shape[1] % 128 != 0:
            return f"shape {tuple(w.shape)} (needs V % {TP} == 0, K % 128 == 0)"
        if torch.cuda.get_device_capability(w.device) not in ((10, 0), (10, 3)):
            return f"SM {torch.cuda.get_device_capability(w.device)} (needs 100 / 103)"
        try:
            importlib.import_module("torch.distributed._symmetric_memory")
        except ImportError as exc:
            return f"no torch symmetric memory ({exc!r})"
        return ""

    def setup(self, lm_head) -> None:
        """Collective (every rank of WORLD, in lockstep): node groups, symmetric buffers, bitwise checks."""
        self.setup_done = True
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            logger.warning(
                f"{_TAG}: not taken (torch.distributed is not initialized); replicated head kept"
            )
            return
        t0 = time.time()
        rank, world = dist.get_rank(), dist.get_world_size()
        dev = torch.device("cuda", torch.cuda.current_device())
        reason = self._local_reason(lm_head)
        w = getattr(lm_head, "weight", None)
        V, K = (int(w.shape[0]), int(w.shape[1])) if not reason else (0, 0)
        host = socket.gethostname()
        hkey = int(hashlib.md5(host.encode(), usedforsecurity=False).hexdigest()[:12], 16)
        info = torch.tensor([hkey, int(not reason), V, K], dtype=torch.int64, device=dev)
        allinfo = torch.empty((world, 4), dtype=torch.int64, device=dev)
        dist.all_gather_into_tensor(allinfo, info)
        rows = allinfo.tolist()
        nodes: dict = {}
        for i, r in enumerate(rows):
            nodes.setdefault(r[0], []).append(i)
        groups = sorted((sorted(g) for g in nodes.values()), key=lambda g: g[0])
        why = ""
        if not all(r[1] for r in rows):
            why = f"rank-local precondition failed on ranks {[i for i, r in enumerate(rows) if not r[1]]}"
            if reason:
                why += f" (here: {reason})"
        elif any(r[2:] != rows[0][2:] for r in rows):
            why = "head shapes differ across ranks"
        elif any(len(g) != TP for g in groups):
            why = f"ranks per node {[len(g) for g in groups]} (needs {TP})"
        if why:
            if rank == 0 or reason:
                logger.warning(f"{_TAG}: not taken on any rank: {why}; replicated head kept")
            return
        mine = mypg = None
        for g in groups:  # world-collective, the same order on every rank
            pg = dist.new_group(ranks=g)
            if rank in g:
                mine, mypg = g, pg
        import torch.distributed._symmetric_memory as symm_mem

        gname = mypg.group_name
        if hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(gname)
        mcap = self.mcap
        Vs = V // TP
        s = _State()
        s.rank, s.group, s.me, s.V, s.K, s.Vs = rank, mine, mine.index(rank), V, K, Vs
        s.w_ptr = w.data_ptr()
        s.ws = w[s.me * Vs : (s.me + 1) * Vs]
        s.xs = symm_mem.empty((TP * mcap, K), dtype=torch.bfloat16, device=dev)
        s.st = symm_mem.empty((TP * mcap, Vs), dtype=torch.bfloat16, device=dev)
        s.xs.zero_()
        s.st.zero_()
        s.hx = symm_mem.rendezvous(s.xs, gname)
        s.hs = symm_mem.rendezvous(s.st, gname)
        if s.hx.rank != s.me or s.hx.world_size != TP or s.hs.rank != s.me:
            raise RuntimeError(
                f"{_TAG}: symmetric memory ranks ({s.hx.rank}, {s.hs.rank}) of {s.hx.world_size} do not match the "
                f"node group index {s.me} of {TP}"
            )
        s.px = [s.hx.get_buffer(j, (TP * mcap, K), torch.bfloat16) for j in range(TP)]
        s.ps = [s.hs.get_buffer(j, (TP * mcap, Vs), torch.bfloat16) for j in range(TP)]
        # (a) Per row count: cuBLAS on the [4m, K] x [V/4, K] shard GEMM (the exact call and buffers of the path)
        # equals the stock head lm_head(x).float() element for element, for all 4 vocab shards and row blocks.
        g = torch.Generator(device=dev)
        g.manual_seed(20261108 + rank)
        X = torch.randn((TP * mcap, K), generator=g, device=dev, dtype=torch.float32).to(
            torch.bfloat16
        )
        ok = torch.zeros(mcap + 1, dtype=torch.int32, device=dev)
        bad_rows = []
        # Descending m: each smaller step reuses the caching allocator's largest blocks.
        for m in range(mcap, 0, -1):
            xin = s.xs[: TP * m]
            xin.copy_(X[: TP * m])
            good = True
            if m <= FUSED_LMHEAD_MAX_ROWS:
                refs = [lm_head(X[b * m : (b + 1) * m]).float() for b in range(TP)]
                for j in range(TP):
                    torch.matmul(xin, w[j * Vs : (j + 1) * Vs].t(), out=s.st[: TP * m])
                    for b in range(TP):
                        got = s.st[b * m : (b + 1) * m].float()
                        ref = refs[b][:, j * Vs : (j + 1) * Vs].contiguous()
                        good = good and torch.equal(got.view(torch.int32), ref.view(torch.int32))
                del refs
            else:
                # One reference block at a time keeps the peak at the smaller row counts' level.
                for b in range(TP):
                    ref = lm_head(X[b * m : (b + 1) * m]).float()
                    for j in range(TP):
                        torch.matmul(xin, w[j * Vs : (j + 1) * Vs].t(), out=s.st[: TP * m])
                        got = s.st[b * m : (b + 1) * m].float()
                        part = ref[:, j * Vs : (j + 1) * Vs].contiguous()
                        good = good and torch.equal(got.view(torch.int32), part.view(torch.int32))
                    del ref
            ok[m] = int(good)
            if not good:
                bad_rows.append(m)
        del X
        # A rank-uniform table (and every rank's checks ordered before the self-test).
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        s.ok = [bool(v) for v in ok.tolist()]
        # (b) An eager self-test of the whole path on the real weight, every group rank with the same m in lockstep.
        mism = torch.zeros(1, dtype=torch.int64, device=dev)
        tested = []
        selftest = (8, 35, 40, 64, 112, 128) + ((7 * (mcap // 8), mcap) if mcap > 128 else ())
        for m in selftest:
            if m > mcap or not s.ok[m]:
                continue
            x = torch.randn((m, K), generator=g, device=dev, dtype=torch.float32).to(torch.bfloat16)
            out = self._run(x, s)
            ref = lm_head(x).float()
            mism += (out.view(torch.int32) != ref.view(torch.int32)).sum()
            tested.append(m)
        dist.all_reduce(mism, op=dist.ReduceOp.SUM)
        nmism = int(mism.item())
        if nmism:
            s.ok = [False] * (mcap + 1)
        torch.cuda.synchronize()
        self.state = s
        nok = sum(s.ok[1:])
        msg = (
            f"{_TAG}: {'engaged' if nok else 'NOT engaged'} rank={rank} group={mine} index={s.me} vocab shard "
            f"[{s.me * Vs}, {(s.me + 1) * Vs}) of {V}; symmetric rows [{TP * mcap}, {K}] + staging [{TP * mcap}, "
            f"{Vs}] bf16 = {(s.xs.numel() + s.st.numel()) * 2 / 2**20:.1f} MiB; row counts bitwise vs the stock "
            f"head {nok}/{mcap} (local misses {sorted(bad_rows)[:8]}); eager self-test rows {tested}: {nmism} "
            f"mismatched logits; setup {time.time() - t0:.1f} s"
        )
        (logger.warning if nmism or bad_rows else logger.info)(msg)
        if self.with_partials:
            self._setup_partials(groups)

    def _setup_partials(self, groups: List[List[int]]) -> None:
        """Collective over WORLD, right after the head's own setup: one symmetric int64 key buffer
        [rows per rank, 4 * NS_MAX] per rank of the head's node group (the target verify argmax)."""
        s = self.state
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        mypg = None
        for g in groups:  # world-collective, the same order on every rank
            pg = dist.new_group(ranks=list(g))
            if s.rank in g:
                mypg = pg
        gname = mypg.group_name
        if hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(gname)
        dev = torch.device("cuda", torch.cuda.current_device())
        p = _Partials()
        p.width = TP * _tk.NS_MAX
        p.buf = symm_mem.empty((self.mcap, p.width), dtype=torch.int64, device=dev)
        p.buf.fill_(_tk.KEY_MIN)
        p.h = symm_mem.rendezvous(p.buf, gname)
        p.peers = [p.h.get_buffer(j, (self.mcap, p.width), torch.int64) for j in range(TP)]
        torch.cuda.synchronize()
        dist.barrier()
        self.partials = p
        logger.info(
            f"{_TAG}: verify argmax key buffers ready rank={s.rank} group={s.group} [{self.mcap}, {p.width}] int64"
        )

    # ------------------------------------------------------------------------------------------------------------------
    # The path
    # ------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _barrier(handle) -> None:
        try:
            handle.barrier(channel=0, timeout_ms=LMHEAD_TP_TIMEOUT_MS)
        except TypeError:  # a torch without the timeout argument
            handle.barrier(channel=0)

    def _push_gemm(self, x: torch.Tensor, s: _State) -> Tuple[torch.Tensor, int]:
        """Steps 1 to 3: push this rank's rows, barrier, the shard GEMM into the staging buffer."""
        m, k = x.shape
        if not x.is_contiguous():
            x = x.contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        n = m * k
        _push_kernel[(triton.cdiv(n, _PUSH_BLOCK), TP)](
            x, s.px[0], s.px[1], s.px[2], s.px[3], n, s.me * n, BLOCK=_PUSH_BLOCK, num_warps=8
        )
        self._barrier(s.hx)
        torch.matmul(s.xs[: TP * m], s.ws.t(), out=s.st[: TP * m])
        return x, m

    def _pull(self, s: _State, m: int, dtype: torch.dtype, device) -> torch.Tensor:
        out = torch.empty((m, s.V), dtype=dtype, device=device)
        kernel = _pull_kernel if dtype == torch.float32 else _tk.pull_bf16_kernel
        kernel[(triton.cdiv(s.Vs, _BN), TP, triton.cdiv(m, _BM))](
            s.ps[0],
            s.ps[1],
            s.ps[2],
            s.ps[3],
            out,
            s.me * m,
            m,
            s.Vs,
            s.Vs,
            s.V,
            BM=_BM,
            BN=_BN,
            num_warps=8,
        )
        return out

    def _run(self, x: torch.Tensor, s: _State) -> torch.Tensor:
        """The fp32 logits of this rank's x [m, K] (every group rank calls it with the same m)."""
        x, m = self._push_gemm(x, s)
        self._barrier(s.hs)
        return self._pull(s, m, torch.float32, x.device)

    def run_bf16(self, x: torch.Tensor, s: _State) -> torch.Tensor:
        """The bf16 logits [m, V] (the same bf16 values, no widening)."""
        x, m = self._push_gemm(x, s)
        self._barrier(s.hs)
        return self._pull(s, m, torch.bfloat16, x.device)

    def run_tokens(self, x: torch.Tensor, s: _State, also_pull: bool = False):
        """The push / barrier / shard GEMM, then the shard-argmax keys into the owners' key buffers, the second
        barrier and the combine: the int64 greedy tokens of this rank's m rows (and with `also_pull` the fp32
        logits too, for a graph that keeps them)."""
        part = self.partials
        x, m = self._push_gemm(x, s)
        rows = TP * m
        ns = _tk.splits_for(rows, x.device)
        span = _tk.span_for(s.Vs, ns)
        p = part.peers
        _tk.shard_keys_kernel[(rows, ns)](
            s.st,
            s.Vs,
            p[0],
            p[1],
            p[2],
            p[3],
            m,
            s.me,
            part.width,
            s.me * s.Vs,
            s.Vs,
            span,
            ns,
            BLOCK=_tk.TBLOCK,
            NSTAGES=1,
            num_warps=_tk.TWARPS,
        )
        self._barrier(s.hs)
        tokens = torch.empty((m,), dtype=torch.int64, device=x.device)
        _tk.combine_kernel[(m,)](part.buf, part.width, TP * ns, tokens, NPB=_tk.NPB, num_warps=1)
        logits = self._pull(s, m, torch.float32, x.device) if also_pull else None
        return tokens, logits

    def eligible(self, x: torch.Tensor, lm_head, attn_metadata) -> Optional[_State]:
        """The state when this head call runs the collective path (a captured decode-only graph, the set-up weight,
        a verified row count), else None."""
        s = self.state
        if (
            s is None
            or not _decode_graph(attn_metadata)
            or not torch.cuda.is_current_stream_capturing()
        ):
            return None
        w = getattr(lm_head, "weight", None)
        m = int(x.shape[0]) if x.dim() == 2 else -1
        take = (
            isinstance(w, torch.Tensor)
            and w.data_ptr() == s.w_ptr
            and tuple(w.shape) == (s.V, s.K)
            and x.dim() == 2
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[1] == s.K
            and 0 < m <= self.mcap
            and s.ok[m]
        )
        return s if take else None

    def maybe_setup(self, lm_head, attn_metadata) -> None:
        """Run the collective setup in the first eager call with decode-graph metadata (the first CUDA-graph warmup
        forward, which every rank reaches in lockstep)."""
        if (
            not self.setup_done
            and _decode_graph(attn_metadata)
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.setup(lm_head)

    def logits(self, x: torch.Tensor, lm_head, attn_metadata, role: str) -> Optional[torch.Tensor]:
        """fp32 logits from the vocab-parallel head, or None when the replicated head must run."""
        self.maybe_setup(lm_head, attn_metadata)
        if self.state is None or not torch.cuda.is_current_stream_capturing():
            return None
        m = int(x.shape[0]) if x.dim() == 2 else -1
        s = self.eligible(x, lm_head, attn_metadata)
        if s is None:
            if _decode_graph(attn_metadata):
                self._log_once(
                    (role, m, "no"),
                    f"{_TAG} capture role={role} rows={m}: replicated head "
                    "(not eligible or row count not verified)",
                )
            return None
        self._log_once(
            (role, m), f"{_TAG} capture role={role} rows={m}: TP{TP} head (group {s.group})"
        )
        return self._run(x, s)

    def _log_once(self, key, msg: str) -> None:
        if key not in self._logged:
            self._logged.add(key)
            if self.state is None or self.state.rank == 0:
                logger.info(msg)


def _decode_graph(attn_metadata) -> bool:
    """A decode-only step of a CUDA-graph batch."""
    return (
        attn_metadata is not None
        and bool(getattr(attn_metadata, "is_cuda_graph", False))
        and getattr(attn_metadata, "num_contexts", 1) == 0
    )
