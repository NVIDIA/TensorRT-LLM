# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vocab-parallel decode LM head under attention DP, bit for bit the replicated head `lm_head(x).float()`.

With attention DP every rank streams the whole replicated bf16 head [V, K] (2.46 GB for MiniMax-M3.1) for its own few
rows, twice per DSpark step (target verify head + drafter head; both go through the ModelCore's logits processor,
`logits.DepLogitsProcessor`). Here the 4 ranks of a node split the vocab. Inside a captured decode CUDA graph each
rank
  1. pushes its m rows into slot r of every group peer's symmetric row buffer (one Triton kernel, NVLink stores),
  2. device barrier (all 4m rows have landed everywhere),
  3. multiplies the 4m rows by its contiguous vocab shard W[j*V/4:(j+1)*V/4] with cuBLASLt into its symmetric staging
     buffer (bf16 out, at a configuration fixed at setup that sums each output as the replicated GEMM does, below),
  4. device barrier (every shard is ready),
  5. pulls its own rows' 4 logit shards from the peers' staging buffers into fresh fp32 [m, V] logits (one Triton
     kernel).
No third barrier: a peer's next push into my row buffer comes after barrier 4 (my GEMM has read it), and my next GEMM
into my staging buffer comes after the next barrier 2 (every peer's pull of it has finished).

Rank uniformity (a collective path must be taken by all 4 ranks or by none):
  * the path is recorded only while capturing a decode graph (attn_metadata.is_cuda_graph, no context requests).
    Attention-DP decode graphs are rank-uniform: the graph runner all-gathers can_run_cuda_graph and the batch size
    and pads every rank to the max, so the 4 ranks replay graphs with the same row counts and the same barriers.
    Eager steps keep the replicated head and run no collective;
  * every decision taken at capture depends only on rank-uniform inputs (row count, dtypes, the all-reduced table of
    served row counts, the caller's role);
  * setup (node groups, symmetric buffers and the shard GEMM configuration per row count, agreed over WORLD) runs
    once, collectively, in the first CUDA-graph warmup forward, which every rank of the attention-DP group reaches in
    lockstep (graph warmup runs the same shapes in the same order everywhere).
Requires torch.distributed, 4 ranks per node, a bf16 unquantized unsharded head with V % 4 == 0, SM 100 / 103.
Otherwise setup declines on every rank (logged) and nothing changes.

`pull_by_position(K)` (the DSpark drafter head of an ancestral block, armed by `worker.DepDSparkWorker`): step 5
pulls the rows of each block position k (rows r * K + k) as its own launch on a side stream with an event after it; the
consumer (`take_pending`) waits for position k's event before position k's draw, so the later positions are pulled
while the earlier ones are drawn. Same values (the same bf16 -> fp32 copy). The barriers are those of the plain call,
so a rank pulling by position and a rank pulling at once stay in step.

`keep_shards(K)` (the DSpark drafter head of an ancestral block drawn vocab-parallel, armed by
`worker.DepDSparkWorker` when `markov_vp.ready`): step 5 is skipped; the returned [m, V] tensor is left unwritten
and `take_shards` hands its consumer (`markov_vp`) the group's staging buffers instead. The barriers are those of
the plain call.

Step 3's cuBLASLt configuration is fixed at setup for each row count m = 1..MCAP (`_shard_cfgs`) from cuBLASLt's
heuristic alone: no GEMM runs and no output is compared. The query is `mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs`,
the one the family's fc shard uses, with this file's cuBLASLt descriptor and 32 MiB workspace. The replicated head at
m rows runs the heuristic's first-ranked configuration for the full [m, K] x [V, K]^T GEMM. Then:
  * if that configuration splits K (SPLITK_NUM > 1), the shard [g m, K] x [V/g, K]^T runs that same configuration, so
    each output is the same sum of the same K-split partials;
  * otherwise each output of the replicated head is one in-order K chain, which every non-split-K configuration
    computes alike, so the shard runs the first non-split-K configuration among the heuristic's top
    `_SHARD_CANDIDATES` (16) for the shard's own shape;
  * in both cases a candidate is taken only if cuBLASLt accepts it for the shard (AlgoCheck, workspace within 32 MiB);
    a row count with no accepted candidate keeps the stock (replicated) head.
The table of row counts with a configuration is then all-reduced with MIN over WORLD, so a row count is served only
where every rank has one. `test_dep_spec_gpu.py` checks every served row count bitwise against the stock head at
this head's shape on one GPU; `test_dep_lmhead_tp_multi_gpu.py` runs the whole four-rank path against it.

`MCAP` rows per rank are covered: the symmetric buffers are sized 4 x MCAP rows and the configurations cover
1..MCAP.

At 32 ranks a wide group of G = 16 ranks (4 whole nodes of one multi-node NVLink domain, in rank order) serves the
target verify head beside the node-local groups above, which stay set up. Its buffers are torch symmetric memory too,
which maps a peer on another node through a fabric handle; peer buffers are reached through device pointer tables. The
steps are the same five with G in place of 4. `WIDE_ROWS` caps the row counts the wide group serves; larger row
counts take the node-local group. The drafter head always takes the node-local group: whether a step drafts greedy or
sampled is each rank's own (the CUDA-graph key is not agreed over the group), and only the node-local call is the same
collective in both. The wide rank with node-local index p on the n-th node of its group holds the vocab slice
q = p * G/4 + n of width V/G. Its shard GEMM takes its configuration the same way, and the served row counts are
all-reduced (a row count is served only where every rank has a configuration). A multi-node group needs fabric
handle support on every rank; any decline keeps the node-local path.
"""

import hashlib
import socket
import time
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.distributed.pg_utils import new_process_group
from tensorrt_llm.logger import logger

#: Ranks of the node-local head group.
TP = 4
#: Rows per rank the head covers (8 tokens x 22 requests).
MCAP = 176
#: The wide head group per world size (0: none).
WIDE_GROUP = {16: 0, 32: 16}
#: Rows per rank up to which the wide group serves the target head.
WIDE_ROWS = {16: 40}
#: The configuration fields of `mv2_minimax_m3::minimax_m31_fc_heuristic_cfgs` (ALGO_ID, TILE_ID, SPLITK_NUM,
#: REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID), and SPLITK_NUM's index.
_CFG_LEN = 9
_SPLITK = 2
#: The shard GEMM's heuristic configurations searched for a non-split-K one.
_SHARD_CANDIDATES = 16
_TIMEOUT_MS = 600000  # barrier wait before a device trap
_PUSH_BLOCK = 4096
_BM, _BN = 8, 1024

_STATE = None  # _TPState after a successful setup
_WSTATE = None  # _TPState of the wide group after a successful wide setup
_WIDE = [0]  # the wide group size of this deployment (configure)
_SETUP_DONE = False
_LOGGED = set()
_POS_PULL = [0]  # block positions K armed by pull_by_position (0: one pull)
_PENDING = {}  # logits data_ptr -> per-position pull events (pull_by_position; popped by take_pending)
_KEEP = [0]  # block positions K armed by keep_shards (0: pull as usual)
_SHARDS = {}  # logits data_ptr -> (state, rows, positions) of a head call that kept its shards (popped by take_shards)


def configure(world_size: int) -> None:
    """Fix the wide group of this deployment, at load."""
    _WIDE[0] = WIDE_GROUP[world_size]


def _log(msg: str, warn: bool = False) -> None:
    (logger.warning if warn else logger.info)(msg)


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
    # out[m, j*VS + c] = float(s_j[row0 + m, c]) for this rank's MR rows; grid (cdiv(VS, BN), 4, cdiv(MR, BM))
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


@triton.jit(do_not_specialize=["row0", "nreq", "p0"])
def _pull_pos_kernel(
    s0,
    s1,
    s2,
    s3,
    out,
    row0,
    nreq,
    npos,
    p0,
    NP: tl.constexpr,
    VS,
    s_stride,
    o_stride,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # _pull_kernel for the rows r * npos + p (r < nreq, p0 <= p < p0 + NP) of this rank's block:
    # out[m, j*VS + c] = float(s_j[row0 + m, c]); grid (cdiv(VS, BN), 4, cdiv(nreq * NP, BM))
    pc = tl.program_id(0)
    j = tl.program_id(1)
    pm = tl.program_id(2)
    i = pm * BM + tl.arange(0, BM)
    om = (i // NP) * npos + p0 + i % NP
    oc = pc * BN + tl.arange(0, BN)
    msk = (i[:, None] < nreq * NP) & (oc[None, :] < VS)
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


# Wide-group kernels: peer buffers are the pointers in a device table (int64).
@triton.jit
def _push_wide_kernel(src, dst_tab, n, off, BLOCK: tl.constexpr):
    # d_j[off:off + n] = src[0:n] (flat bf16 rows) for the G group ranks' row buffers; program_id(1) = j.
    pid = tl.program_id(0)
    j = tl.program_id(1)
    dst = tl.load(dst_tab + j).to(tl.pointer_type(tl.bfloat16))
    o = pid * BLOCK + tl.arange(0, BLOCK)
    msk = o < n
    v = tl.load(src + o, mask=msk)
    tl.store(dst + off + o, v, mask=msk)


@triton.jit(do_not_specialize=["row0", "MR"])
def _pull_wide_kernel(
    src_tab, out, row0, MR, VS, s_stride, o_stride, BM: tl.constexpr, BN: tl.constexpr
):
    # out[m, q*VS + c] = float(s_q[row0 + m, c]) for this rank's MR rows, s_q the staging buffer of the rank holding
    # vocab slice q (src_tab is ordered by slice); grid (cdiv(VS, BN), G, cdiv(MR, BM))
    pc = tl.program_id(0)
    q = tl.program_id(1)
    pm = tl.program_id(2)
    src = tl.load(src_tab + q).to(tl.pointer_type(tl.bfloat16))
    om = pm * BM + tl.arange(0, BM)
    oc = pc * BN + tl.arange(0, BN)
    msk = (om[:, None] < MR) & (oc[None, :] < VS)
    v = tl.load(src + (row0 + om)[:, None] * s_stride + oc[None, :], mask=msk)
    tl.store(out + om[:, None] * o_stride + (q * VS + oc)[None, :], v.to(tl.float32), mask=msk)


class _Lt:
    """cuBLASLt through ctypes: the bf16 x fp32-accumulate matmul torch.matmul(x, w.t(), out=y) runs, with a given
    algorithm configuration (the library torch loaded)."""

    COMPUTE_32F, R_32F, R_16BF = 68, 0, 14
    DESC_TRANSA, DESC_TRANSB = 3, 4
    CFG_SIZES = (
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        2,
        2,
    )  # ID, TILE_ID, ..., INNER_SHAPE_ID, CLUSTER_SHAPE_ID (attributes 0..8)
    WS_BYTES = 32 << 20

    def __init__(self, dev):
        import ctypes

        self.c = ctypes
        lib = None
        with open("/proc/self/maps") as f:
            for line in f:
                if "libcublasLt.so" in line:
                    lib = line.split()[-1]
                    break
        self.L = ctypes.CDLL(lib or "libcublasLt.so")
        self.h = ctypes.c_void_p()
        self._ok(self.L.cublasLtCreate(ctypes.byref(self.h)), "create")
        self.desc = ctypes.c_void_p()
        self._ok(
            self.L.cublasLtMatmulDescCreate(ctypes.byref(self.desc), self.COMPUTE_32F, self.R_32F),
            "desc",
        )
        for attr, op in (
            (self.DESC_TRANSA, 1),
            (self.DESC_TRANSB, 0),
        ):  # A = w: CUBLAS_OP_T, B = x: CUBLAS_OP_N
            v = ctypes.c_int(op)
            self._ok(
                self.L.cublasLtMatmulDescSetAttribute(
                    self.desc, attr, ctypes.byref(v), ctypes.c_size_t(4)
                ),
                "trans",
            )
        self.ws = torch.empty(self.WS_BYTES, dtype=torch.uint8, device=dev)
        self.alpha, self.beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
        self.plans = {}  # (M, N, K) -> (layouts A, B, D, algo)

    @staticmethod
    def _ok(st, what):
        if st != 0:
            raise RuntimeError(f"cublasLt {what}: status {st}")

    def plan(self, M: int, N: int, K: int, cfg) -> None:
        """Layouts and the configured algorithm for y[M, N] = x[M, K] @ w[N, K]^T; raises if cuBLASLt rejects it, after
        destroying the layouts it created. An accepted plan's layouts live as long as the process's head state."""
        lay = []
        try:
            self._plan(M, N, K, cfg, lay)
        except RuntimeError:
            for p in lay:
                self.L.cublasLtMatrixLayoutDestroy(p)
            raise

    def _plan(self, M: int, N: int, K: int, cfg, lay: list) -> None:
        c, L = self.c, self.L
        for rows, cols, ld in ((K, N, K), (K, M, K), (N, M, N)):  # column-major: w^T op, x, y
            p = c.c_void_p()
            self._ok(L.cublasLtMatrixLayoutCreate(c.byref(p), self.R_16BF, c.c_uint64(rows), c.c_uint64(cols),
                                                  c.c_int64(ld)), "layout")  # fmt: skip
            lay.append(p)
        algo = (c.c_uint64 * 8)()
        bf = self.R_16BF
        st = L.cublasLtMatmulAlgoInit(self.h, self.COMPUTE_32F, self.R_32F, bf, bf, bf, bf, c.c_int(int(cfg[0])),
                                      c.byref(algo))  # fmt: skip
        self._ok(st, "algo init")
        for attr in range(1, 9):
            size = self.CFG_SIZES[attr]
            v = (c.c_uint32 if size == 4 else c.c_uint16)(int(cfg[attr]))
            st = L.cublasLtMatmulAlgoConfigSetAttribute(
                c.byref(algo), attr, c.byref(v), c.c_size_t(size)
            )
            self._ok(st, f"config {attr}")
        res = (
            c.c_uint8 * 96
        )()  # cublasLtMatmulHeuristicResult_t: algo (64 B), workspaceSize (size_t), ...
        self._ok(L.cublasLtMatmulAlgoCheck(self.h, self.desc, lay[0], lay[1], lay[2], lay[2], c.byref(algo),
                                           c.byref(res)), "algo check")  # fmt: skip
        if c.c_uint64.from_address(c.addressof(res) + 64).value > self.WS_BYTES:
            raise RuntimeError("workspace above 32 MiB")
        self.plans[(M, N, K)] = (lay, algo)

    def matmul(self, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
        c = self.c
        lay, algo = self.plans[(x.shape[0], w.shape[0], x.shape[1])]
        self._ok(self.L.cublasLtMatmul(
            self.h, self.desc, c.byref(self.alpha), c.c_void_p(w.data_ptr()), lay[0], c.c_void_p(x.data_ptr()),
            lay[1], c.byref(self.beta), c.c_void_p(y.data_ptr()), lay[2], c.c_void_p(y.data_ptr()), lay[2],
            c.byref(algo), c.c_void_p(self.ws.data_ptr()), c.c_size_t(self.WS_BYTES),
            c.c_void_p(torch.cuda.current_stream().cuda_stream),
        ), "matmul")  # fmt: skip


def _shard_gemm(s, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
    """y = x @ w^T (bf16 [g m, K] x [V/g, K] -> [g m, V/g]) at the configuration fixed for this row count."""
    s.lt.matmul(x, w, y)


def _heuristic_cfgs(op, w: torch.Tensor, rows: int, count: int):
    flat = [int(v) for v in op(w, rows, count)]
    return [tuple(flat[i : i + _CFG_LEN]) for i in range(0, len(flat) - _CFG_LEN + 1, _CFG_LEN)]


def _shard_cfgs(lt, w: torch.Tensor, ws: torch.Tensor, g: int, rows: int) -> dict:
    """{m: configuration} of the shard GEMM [g m, K] x `ws`^T for m in 1..rows (module docstring), planned on `lt`;
    row counts without an accepted configuration are left out. cuBLASLt's heuristic only: no GEMM runs."""
    from ...ops.gemm.m31_fc_shard import fc_heuristic_op

    op = fc_heuristic_op()
    if op is None:
        return {}
    K, Vs = int(w.shape[1]), int(ws.shape[0])
    cfgs = {}
    for m in range(1, rows + 1):
        full = _heuristic_cfgs(op, w, m, 1)
        if not full:
            continue
        if full[0][_SPLITK] != 1:
            candidates = full
        else:
            candidates = [
                c for c in _heuristic_cfgs(op, ws, g * m, _SHARD_CANDIDATES) if c[_SPLITK] == 1
            ]
        for cfg in candidates:
            try:
                lt.plan(g * m, Vs, K, cfg)
            except RuntimeError:  # cuBLASLt declines this configuration for the shard
                continue
            cfgs[m] = cfg
            break
    return cfgs


class _TPState:
    pass


class pull_by_position:
    """Arms the next vocab-parallel head call (rows = requests x npos, request-major) to pull each position on a side
    stream; the caller must hand the result to `take_pending` and wait on the events it returns (which joins the
    side stream back) before the forward ends."""

    def __init__(self, npos: int):
        self.npos = int(npos)

    def __enter__(self):
        _POS_PULL[0] = self.npos
        return self

    def __exit__(self, *exc):
        _POS_PULL[0] = 0
        return False


class keep_shards:
    """Arms the next vocab-parallel head call (rows = requests x npos, request-major) to skip its pull: the caller must
    hand the result to `take_shards` and read the logits only from the group's staging buffers (every group rank
    makes the same call)."""

    def __init__(self, npos: int):
        self.npos = int(npos)

    def __enter__(self):
        _KEEP[0] = self.npos
        return self

    def __exit__(self, *exc):
        _KEEP[0] = 0
        return False


def take_shards(logits: torch.Tensor):
    """(state, rows, positions) of `logits` when its head call kept its shards (`keep_shards`; the tensor itself was
    not written), else None."""
    return _SHARDS.pop(logits.data_ptr(), None) if _SHARDS else None


def discard_handoffs() -> None:
    """Drop the hand-offs of head outputs that no draw took (a step that raised before its draw). The current stream
    first waits for their pending per-position pulls, so an output's memory is not reused while a pull still writes
    it."""
    if _PENDING and not torch.cuda.is_current_stream_capturing():
        stream = torch.cuda.current_stream()
        for events in _PENDING.values():
            stream.wait_event(events[-1])
    _PENDING.clear()
    _SHARDS.clear()


def node_state():
    """The node-local group's state after its setup (the row counts it serves in `.ok`), else None."""
    return _STATE


def take_pending(logits: torch.Tensor):
    """The per-position pull events of `logits` (a head output under pull_by_position; positions of one group share
    an event), or None. The caller waits on events[k] before reading position k and on events[-1] before anything else
    reads the logits."""
    return _PENDING.pop(logits.data_ptr(), None) if _PENDING else None


def _local_reason(lm_head) -> str:
    """'' when this rank can take part; otherwise why not (rank-local facts only, agreed over WORLD afterwards)."""
    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.dim() != 2:
        return "no 2-D CUDA weight"
    if w.dtype != torch.bfloat16 or w.stride(1) != 1 or w.stride(0) != w.shape[1]:
        return f"weight {w.dtype} strides {tuple(w.stride())} (needs contiguous bf16)"
    if getattr(lm_head, "bias", None) is not None or getattr(lm_head, "has_any_quant", False):
        return "bias or quantized head"
    if getattr(lm_head, "output_dtype", None) not in (None, torch.bfloat16):
        return f"logits written as {lm_head.output_dtype} (the shard GEMM writes bf16)"
    if getattr(lm_head, "padding_size", 0) != 0 or getattr(lm_head, "tp_size", 1) != 1:
        return "padded or already tensor-parallel head"
    if w.shape[0] % TP != 0 or w.shape[1] % 128 != 0:
        return f"shape {tuple(w.shape)} (needs V % {TP} == 0, K % 128 == 0)"
    if torch.cuda.get_device_capability(w.device) not in ((10, 0), (10, 3)):
        return f"SM {torch.cuda.get_device_capability(w.device)} (needs 100 / 103)"
    try:
        import torch.distributed._symmetric_memory as _symm_check  # noqa: F401 (the alias keeps 'torch' global)
    except ImportError as exc:  # pragma: no cover
        return f"no torch symmetric memory ({exc!r})"
    return ""


def _barrier(handle, channel: int) -> None:
    try:
        handle.barrier(channel=channel, timeout_ms=_TIMEOUT_MS)
    except TypeError:  # older torch: no timeout argument
        handle.barrier(channel=channel)


def _run_tp(x: torch.Tensor, s) -> torch.Tensor:
    """The vocab-parallel head for this rank's x [m, K] (every group rank calls it with the same m)."""
    m, k = x.shape
    if not x.is_contiguous():
        x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    n = m * k
    _push_kernel[(triton.cdiv(n, _PUSH_BLOCK), TP)](
        x, s.px[0], s.px[1], s.px[2], s.px[3], n, s.me * n, BLOCK=_PUSH_BLOCK, num_warps=8
    )
    _barrier(s.hx, 0)
    _shard_gemm(s, s.xs[: TP * m], s.ws, s.st[: TP * m])
    _barrier(s.hs, 0)
    out = torch.empty((m, s.V), dtype=torch.float32, device=x.device)
    if _KEEP[0] > 0 and m % _KEEP[0] == 0:
        _SHARDS[out.data_ptr()] = (s, m, _KEEP[0])
        return out
    npos = _POS_PULL[0]
    side = getattr(s, "pull_stream", None)
    if npos > 1 and m % npos == 0 and side is not None:
        nreq = m // npos
        side.wait_stream(torch.cuda.current_stream())
        events = []
        with torch.cuda.stream(side):
            for p0 in range(npos):
                _pull_pos_kernel[(triton.cdiv(s.Vs, _BN), TP, triton.cdiv(nreq, _BM))](
                    s.ps[0], s.ps[1], s.ps[2], s.ps[3], out, s.me * m, nreq, npos, p0, 1, s.Vs, s.Vs, s.V,
                    BM=_BM, BN=_BN, num_warps=8,
                )  # fmt: skip
                ev = torch.cuda.Event()
                ev.record(side)
                events.append(ev)
        _PENDING[out.data_ptr()] = events
        if ("pull_by_position", m, npos) not in _LOGGED:
            _LOGGED.add(("pull_by_position", m, npos))
            _log(
                f"[M3.1 sm103 DEP] LM head pull by position: rows={m} = {nreq} x {npos} positions on a side stream "
                f"(rank {s.rank})"
            )
        return out
    _pull_kernel[(triton.cdiv(s.Vs, _BN), TP, triton.cdiv(m, _BM))](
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


def _run_wide(x: torch.Tensor, s) -> torch.Tensor:
    """The wide-group head for this rank's x [m, K] (every group rank calls it with the same m)."""
    m, k = x.shape
    if not x.is_contiguous():
        x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    g, n = s.g, m * k
    _push_wide_kernel[(triton.cdiv(n, _PUSH_BLOCK), g)](
        x, s.px_tab, n, s.me * n, BLOCK=_PUSH_BLOCK, num_warps=8
    )
    _barrier(s.hx, 0)
    _shard_gemm(s, s.xs[: g * m], s.ws, s.st[: g * m])
    _barrier(s.hs, 0)
    out = torch.empty((m, s.V), dtype=torch.float32, device=x.device)
    _pull_wide_kernel[(triton.cdiv(s.Vs, _BN), g, triton.cdiv(m, _BM))](
        s.ps_tab, out, s.me * m, m, s.Vs, s.Vs, s.V, BM=_BM, BN=_BN, num_warps=8
    )
    return out


def _fabric_reason() -> str:
    """'' when this GPU exports fabric handles (needed to map a peer on another node of the NVLink domain)."""
    try:
        try:
            from cuda.bindings import driver as cu
        except ImportError:
            from cuda import cuda as cu
        status, value = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
            torch.cuda.current_device(),
        )
    except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
        return f"fabric handle query failed ({exc!r})"
    if status != cu.CUresult.CUDA_SUCCESS:
        return f"fabric handle query returned {status}"
    return "" if value else "no fabric handle support"


def _wide_layout(group, node_groups, g: int):
    """For a wide group (sorted global ranks, made of g // TP whole node groups): per group index j, its node position
    n within the group and its node-local index p, and the vocab slice it holds, q = p * (g // TP) + n."""
    nodes = [ng for ng in node_groups if ng[0] in group]
    pos = {}
    for n, ng in enumerate(nodes):
        for p, r in enumerate(ng):
            pos[r] = (n, p)
    npn = g // TP
    return [(pos[r][0], pos[r][1], pos[r][1] * npn + pos[r][0]) for r in group]


def _wide_pull_order(lay, g: int):
    """Group indices behind rank's pull pointer table: the sources ordered by vocab slice."""
    return sorted(range(g), key=lambda j: lay[j][2])


def _wide_all_ok(err: str, g: int, dev, kept: str = "node-local head kept") -> bool:
    """Collective (every rank of WORLD): True when no rank reports an error; otherwise logs the decline (rank 0 and
    each failing rank) and returns False on every rank."""
    import torch.distributed as dist

    flags = torch.tensor([int(not err)], dtype=torch.int64, device=dev)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if int(flags.item()):
        return True
    if dist.get_rank() == 0 or err:
        _log(
            f"[M3.1 sm103 DEP] LM head TP{g} not taken on any rank: symmetric memory setup "
            "failed on a rank" + (f" (here: {err})" if err else "") + f"; {kept}",
            warn=True,
        )
    return False


def _setup_wide(lm_head, g: int, rows: int, node_groups, ns) -> Optional["_TPState"]:
    """Collective (every rank of WORLD, in lockstep, after the node-local setup): wide groups of g ranks made of whole
    node groups in rank order, symmetric buffers for `rows` rows per rank, and the shard GEMM configuration per row
    count 1..rows. Returns the state (served row counts in .ok) or None on every rank."""
    import torch.distributed as dist

    t0 = time.time()
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    w = lm_head.weight
    V, K = int(w.shape[0]), int(w.shape[1])
    flat = [r for grp in node_groups for r in grp]
    reason = _fabric_reason() if g > TP else ""
    flags = torch.tensor([int(not reason)], dtype=torch.int64, device=dev)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    why = ""
    if world % g or g % TP:
        why = f"world {world} is not a multiple of {g} whole nodes of {TP} ranks"
    elif V % g:
        why = f"vocab {V} % {g} != 0"
    elif not int(flags.item()):
        why = "a rank cannot map peers across nodes" + (f" (here: {reason})" if reason else "")
    if why:
        if rank == 0 or reason:
            _log(
                f"[M3.1 sm103 DEP] LM head TP{g} not taken on any rank: {why}; "
                "node-local head kept",
                warn=True,
            )
        return None
    mine, mypg = None, None
    for i in range(0, world, g):  # world-collective, same order on every rank
        grp = sorted(flat[i : i + g])
        pg = new_process_group(ranks=grp)
        if rank in grp:
            mine, mypg = grp, pg
    import torch.distributed._symmetric_memory as symm_mem

    gname = mypg.group_name
    try:
        symm_mem.enable_symm_mem_for_group(gname)
    except (AttributeError, RuntimeError, FutureWarning):  # newer torch registers the group itself
        pass
    Vs = V // g
    lay = _wide_layout(mine, node_groups, g)
    s = _TPState()
    s.g, s.rank, s.group, s.me, s.V, s.K, s.Vs, s.rows = (
        g,
        rank,
        mine,
        mine.index(rank),
        V,
        K,
        Vs,
        rows,
    )
    s.node, s.gname = ns, gname
    my_n, my_p, my_q = lay[s.me]
    s.q = my_q
    s.w_ptr = w.data_ptr()
    s.ws = w[my_q * Vs : (my_q + 1) * Vs]
    # Symmetric buffers span the group's nodes. A failure on any rank (the allocation, or the handle exchange and
    # mapping of a peer on another node) declines the wide group on every rank together, before any wide call: each
    # step's result is agreed over WORLD before the next rendezvous, so no rank enters a rendezvous that a peer skips.
    err = ""
    try:
        s.xs = symm_mem.empty((g * rows, K), dtype=torch.bfloat16, device=dev)
        s.xs.zero_()
        s.st = symm_mem.empty((g * rows, Vs), dtype=torch.bfloat16, device=dev)
        s.st.zero_()
    except RuntimeError as exc:
        err = f"symmetric allocation failed ({exc!r})"
    if not _wide_all_ok(err, g, dev):
        return None
    try:
        s.hx = symm_mem.rendezvous(s.xs, gname)
        px = [s.hx.get_buffer(j, (g * rows, K), torch.bfloat16) for j in range(g)]
    except RuntimeError as exc:
        err = f"symmetric rendezvous failed ({exc!r})"
    if not _wide_all_ok(err, g, dev):
        return None
    try:
        s.hs = symm_mem.rendezvous(s.st, gname)
        ps = [s.hs.get_buffer(j, (g * rows, Vs), torch.bfloat16) for j in range(g)]
    except RuntimeError as exc:
        err = f"symmetric rendezvous failed ({exc!r})"
    if not _wide_all_ok(err, g, dev):
        return None
    s.px_tab = torch.tensor([t.data_ptr() for t in px], dtype=torch.int64, device=dev)
    s.ps_tab = torch.tensor(
        [ps[j].data_ptr() for j in _wide_pull_order(lay, g)], dtype=torch.int64, device=dev
    )  # ordered by slice
    assert s.hx.rank == s.me and s.hx.world_size == g, (s.hx.rank, s.hx.world_size, s.me)
    assert sorted(q for _, _, q in lay) == list(range(g)) and my_p == ns.me, (lay, ns.me)
    s.lt, s.cfgs = ns.lt, {}
    if s.lt is not None:
        try:
            s.cfgs = _shard_cfgs(s.lt, w, s.ws, g, rows)
        except RuntimeError as exc:  # the heuristic query failed
            _log(
                f"[M3.1 sm103 DEP] LM head TP{g}: no shard GEMM configuration ({exc!r})", warn=True
            )
    ok = torch.tensor([int(m in s.cfgs) for m in range(rows + 1)], dtype=torch.int32, device=dev)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    s.ok = [bool(v) for v in ok.tolist()]
    torch.cuda.synchronize()
    nok = sum(s.ok[1:])
    _log(
        f"[M3.1 sm103 DEP] LM head TP{g} {'engaged' if nok else 'NOT engaged'} rank={rank} "
        f"group={mine} index={s.me} vocab slice {my_q} [{my_q * Vs}, {(my_q + 1) * Vs}) of {V} (node {my_n}, "
        f"node-local index {my_p}); rows per rank <= {rows}; symmetric rows [{g * rows}, {K}] + staging "
        f"[{g * rows}, {Vs}] bf16 = {(s.xs.numel() + s.st.numel()) * 2 / 2**20:.1f} MiB; row counts with a shard GEMM "
        f"configuration {nok}/{rows} (all-reduced; missing {[m for m in range(1, rows + 1) if not s.ok[m]][:8]}); "
        f"setup {time.time() - t0:.1f} s",
        warn=nok < rows,
    )
    return s


def setup(lm_head) -> None:
    """The collective setup (`_setup`) unless it has run: called at the start of the first CUDA-graph warmup forward
    of a decode step, before the vocab-parallel Markov block's setup."""
    if not _SETUP_DONE:
        _setup(lm_head)


def _setup(lm_head) -> None:
    """Collective (every rank of WORLD, in lockstep): node groups, symmetric buffers, shard GEMM configurations. Sets
    _STATE. Runs with no pull_by_position or keep_shards armed, whatever the caller holds."""
    saved = (_POS_PULL[0], _KEEP[0])
    _POS_PULL[0], _KEEP[0] = 0, 0
    try:
        _setup_collective(lm_head)
    finally:
        _POS_PULL[0], _KEEP[0] = saved


def _setup_collective(lm_head) -> None:
    global _STATE, _WSTATE, _SETUP_DONE
    _SETUP_DONE = True
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        _log(
            "[M3.1 sm103 DEP] LM head TP not taken (torch.distributed is not initialized): replicated head kept",
            warn=True,
        )
        return
    t0 = time.time()
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    reason = _local_reason(lm_head)
    w = getattr(lm_head, "weight", None)
    V, K = (int(w.shape[0]), int(w.shape[1])) if not reason else (0, 0)
    host = socket.gethostname()
    hkey = int(hashlib.md5(host.encode(), usedforsecurity=False).hexdigest()[:12], 16)
    info = torch.tensor([hkey, int(not reason), V, K], dtype=torch.int64, device=dev)
    allinfo = torch.empty((world, 4), dtype=torch.int64, device=dev)
    dist.all_gather_into_tensor(allinfo, info)
    rows = allinfo.tolist()
    nodes = {}
    for i, r in enumerate(rows):
        nodes.setdefault(r[0], []).append(i)
    groups = sorted((sorted(g) for g in nodes.values()), key=lambda g: g[0])
    why = ""
    if not all(r[1] for r in rows):
        why = (
            f"rank-local precondition failed on ranks {[i for i, r in enumerate(rows) if not r[1]]}"
        )
        if reason:
            why += f" (here: {reason})"
    elif any(r[2:] != rows[0][2:] for r in rows):
        why = "head shapes differ across ranks"
    elif any(len(g) != TP for g in groups):
        why = f"ranks per node {[len(g) for g in groups]} (needs {TP})"
    if why:
        if rank == 0 or reason:
            _log(
                f"[M3.1 sm103 DEP] LM head TP not taken on any rank: {why}; replicated head kept",
                warn=True,
            )
        return
    mine = None
    for g in groups:  # world-collective, same order on every rank
        pg = new_process_group(ranks=g)
        if rank in g:
            mine, mypg = g, pg
    import torch.distributed._symmetric_memory as symm_mem

    gname = mypg.group_name
    try:
        symm_mem.enable_symm_mem_for_group(gname)
    except (AttributeError, RuntimeError, FutureWarning):  # newer torch registers the group itself
        pass
    Vs = V // TP
    s = _TPState()
    s.rank, s.group, s.me, s.V, s.K, s.Vs = rank, mine, mine.index(rank), V, K, Vs
    s.gname = gname
    s.w_ptr = w.data_ptr()
    s.ws = w[s.me * Vs : (s.me + 1) * Vs]
    # As in the wide setup, each step's result is agreed over WORLD before the next rendezvous, so a failure on any
    # rank keeps the replicated head on every rank.
    err = ""
    try:
        s.xs = symm_mem.empty((TP * MCAP, K), dtype=torch.bfloat16, device=dev)
        s.st = symm_mem.empty((TP * MCAP, Vs), dtype=torch.bfloat16, device=dev)
        s.xs.zero_()
        s.st.zero_()
    except RuntimeError as exc:
        err = f"symmetric allocation failed ({exc!r})"
    if not _wide_all_ok(err, TP, dev, "replicated head kept"):
        return
    try:
        s.hx = symm_mem.rendezvous(s.xs, gname)
        s.px = [s.hx.get_buffer(j, (TP * MCAP, K), torch.bfloat16) for j in range(TP)]
    except RuntimeError as exc:
        err = f"symmetric rendezvous failed ({exc!r})"
    if not _wide_all_ok(err, TP, dev, "replicated head kept"):
        return
    try:
        s.hs = symm_mem.rendezvous(s.st, gname)
        s.ps = [s.hs.get_buffer(j, (TP * MCAP, Vs), torch.bfloat16) for j in range(TP)]
    except RuntimeError as exc:
        err = f"symmetric rendezvous failed ({exc!r})"
    if not _wide_all_ok(err, TP, dev, "replicated head kept"):
        return
    assert s.hx.rank == s.me and s.hx.world_size == TP and s.hs.rank == s.me, (
        s.hx.rank,
        s.hx.world_size,
        s.me,
    )
    try:
        s.pull_stream = torch.cuda.Stream(device=dev)
        s.lt = _Lt(dev)
        s.cfgs = _shard_cfgs(s.lt, w, s.ws, TP, MCAP)
    except (
        OSError,
        AttributeError,
        RuntimeError,
    ) as exc:  # cuBLASLt or the heuristic query is unavailable
        s.lt, s.cfgs = None, {}
        _log(f"[M3.1 sm103 DEP] LM head TP{TP}: no shard GEMM configuration ({exc!r})", warn=True)
    ok = torch.tensor([int(m in s.cfgs) for m in range(MCAP + 1)], dtype=torch.int32, device=dev)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)  # rank-uniform table of served row counts
    s.ok = [bool(v) for v in ok.tolist()]
    torch.cuda.synchronize()
    _STATE = s
    nok = sum(s.ok[1:])
    _log(
        f"[M3.1 sm103 DEP] LM head TP{TP} {'engaged' if nok else 'NOT engaged'} rank={rank} node={host} "
        f"group={mine} index={s.me} vocab shard [{s.me * Vs}, {(s.me + 1) * Vs}) of {V}; symmetric rows "
        f"[{TP * MCAP}, {K}] + staging [{TP * MCAP}, {Vs}] bf16 = {(s.xs.numel() + s.st.numel()) * 2 / 2**20:.1f} MiB; "
        f"row counts with a shard GEMM configuration {nok}/{MCAP} (all-reduced; missing "
        f"{[m for m in range(1, MCAP + 1) if not s.ok[m]][:8]}); setup {time.time() - t0:.1f} s",
        warn=nok < MCAP,
    )
    if _WIDE[0]:
        _WSTATE = _setup_wide(lm_head, _WIDE[0], WIDE_ROWS[_WIDE[0]], groups, s)


def logits(x: torch.Tensor, lm_head, attn_metadata, role: str) -> Optional[torch.Tensor]:
    """fp32 logits from the vocab-parallel head, or None when the replicated head must run.

    Only while capturing an attention-DP decode CUDA graph; the first eager call with decode-graph metadata (the first
    CUDA-graph warmup forward, reached in lockstep by every rank) runs the collective setup. `role` is the caller,
    "target" or "drafter"; only the target head takes the wide group (module docstring)."""
    if (
        attn_metadata is None
        or not getattr(attn_metadata, "is_cuda_graph", False)
        or getattr(attn_metadata, "num_contexts", 1) != 0
    ):
        return None
    if not torch.cuda.is_current_stream_capturing():
        if not _SETUP_DONE:
            _setup(lm_head)
        return None
    s = _STATE
    if s is None:
        return None
    w = getattr(lm_head, "weight", None)
    m = int(x.shape[0]) if x.dim() == 2 else -1
    head_ok = (
        isinstance(w, torch.Tensor)
        and w.data_ptr() == s.w_ptr
        and tuple(w.shape) == (s.V, s.K)
        and x.dim() == 2
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape[1] == s.K
    )
    take = head_ok and 0 < m <= MCAP and s.ok[m]
    ws = _WSTATE
    if (
        role == "target"
        and head_ok
        and ws is not None
        and 0 < m <= ws.rows
        and ws.ok[m]
        and _POS_PULL[0] == 0
    ):
        out = _run_wide(x, ws)
        if (role, m, "wide") not in _LOGGED:
            _LOGGED.add((role, m, "wide"))
            if ws.rank == 0:
                _log(
                    f"[M3.1 sm103 DEP] LM head capture role={role} rows={m}: TP{ws.g} head (group {ws.group})"
                )
        return out
    if not take:
        if (role, m, "no") not in _LOGGED and s.rank == 0:
            _LOGGED.add((role, m, "no"))
            _log(
                f"[M3.1 sm103 DEP] LM head capture role={role} rows={m}: replicated head (not eligible / row count "
                "not verified)"
            )
        return None
    out = _run_tp(x, s)
    if (role, m) not in _LOGGED:
        _LOGGED.add((role, m))
        if s.rank == 0:
            _log(
                f"[M3.1 sm103 DEP] LM head capture role={role} rows={m}: TP{TP} head (group {s.group})"
            )
    return out
