# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sum across a 4-rank TP group of one node in one CuTe DSL Lamport launch, nothing fused.

This target's decode-sized `tp_sum` (bf16 `[rows, hidden]`, `rows <= max_rows(hidden)`) in place
of the multicast NVLink one-shot all-reduce (`mnnvl_allreduce__tp_sum`). The kernel is the plain
sum of TensorRT-LLM PR #23664 (`ops/moe/tep_finalize_allreduce.build_tp_sum`, the
Qwen3.8-Flash-Next NVFP4 tep4 target's), adapted as follows:

* the hidden width is a compile-time parameter (the PR fixes 2560): one compile per (rank,
  hidden), any `hidden % CHUNK == 0`; Qwen4-35B-A3B's 2048 is four CTAs a row;
* one regime only, the PR's small one-shot (`CHUNK` 512 columns a CTA, 64 threads of 8 bf16
  lanes): rows `1..max_rows(hidden)`, at most `MAX_ROWS` and at most one CTA an SM. The PR's
  middle regime (1280 columns a CTA, which 2048 does not divide) and its two-shot regime serve
  29..128 rows, which this target's decode never meets; `tp_sum` keeps the stock op there;
* the slots live in CUDA IPC buffers over the target's TP group (`IpcMemory`, as
  `lamport_allgather__index_split`), so no torch.distributed group is bootstrapped under MPI.

Arithmetic, per lane: every rank's bf16 partial with -0.0 read as +0.0, summed in fp32 in rank
order starting from +0.0, rounded once to bf16 (round to nearest even):

    out = bf16( (((0 + s(x_0)) + s(x_1)) + s(x_2)) + s(x_3) ),   s(-0.0) = +0.0

which is what the MNNVL one-shot kernel computes (`oneshotAllreduceFusionKernel`:
`sanitizeLamportPayload` on every rank's vector, `reduceOneshotDeterministic` adds rank 0..3 into
an fp32 accumulator that starts at 0, `cuda_cast` rounds once; no fast-math, so no flush to
zero). So the two return the same bits on every input, the all -0.0 lane included (+0.0 from
both). The target checks it at build on every row count it routes here (`self_check`).

Transport: three slots of `[4 ranks, max_rows, hidden]` bf16 a rank, every lane bf16 -0.0 (the
not-ready marker; a published lane is never -0.0). A CTA (row, `CHUNK` columns) stores its
16-byte vectors into slot `[slot][this rank][row]` of the three peers' buffers, polls its own
buffer for the peers' vectors (volatile loads of the high lane of each 32-bit word), writes the
marker back into what it read and stores the sum. Its slot comes from an int32 counter per
(row, CTA) in this rank's memory, read after the PDL wait; after the CTA's last read, thread 0
writes the next slot (mod 3). Every rank makes the same calls with the same rows, so a region's
counter takes the same values on every rank, in eager steps and graph replays alike. A rank can
publish a region's call k + 1 before a peer has read call k, but not call k + 2 (it must first
read the peer's call k + 1, made after the peer finished call k), so two slots would already not
collide; the third, as in the PR, leaves a call of margin for the reader's clean to land.

PDL: `griddepcontrol.wait` before any read; the dependents are released right after it (as the
MNNVL op does with `trigger_completion_at_end=False`); they still wait for this grid before
reading its output. Every CTA of a launch must be resident on every rank at once: a launch has
`rows * hidden / CHUNK` CTAs of 64 threads, at most `SMs - 4`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS

__all__ = ["LamportTpSum", "build", "lamport_tp_sum", "max_rows", "reference", "self_check"]

WORLD = 4
SLOTS = 3
#: Columns a CTA sums: 64 threads of 8 bf16 lanes (the PR's `TP_SUM_CHUNK`).
CHUNK = 512
#: Rows a launch serves at most: the MTP-3 verify of 8 requests, `tp_sum`'s MNNVL budget.
MAX_ROWS = 32
#: SMs a launch leaves free, so every CTA is resident while another stream holds a few.
_SPARE_SMS = 4
#: Poll spins (about 67M) before a launch traps on a peer that never publishes.
_SPIN_LIMIT = 1 << 26
#: Two bf16 -0.0 lanes (the not-ready marker) as one 32-bit word, and as int32 for a memset.
_SENTINEL_WORD = -2147450880  # 0x80008000
_SENTINEL_U32 = 0x80008000
_NEG_ZERO_BF16_I16 = -32768  # 0x8000


def max_rows(hidden: int, sms: int) -> int:
    """Rows a launch serves at `hidden` on a device of `sms` SMs (0: none)."""
    if hidden % CHUNK or hidden <= 0:
        return 0
    return max(0, min(MAX_ROWS, (int(sms) - _SPARE_SMS) // (hidden // CHUNK)))


# ---------------------------------------------------------------------------- inline PTX ---
def _asm(res, operands, text, constraints, loc, ip):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_b32_volatile(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(addr, loc, ip)], "ld.volatile.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _st_next_slot(addr: Int64, slot: Int32, tidx: Int32, *, loc=None, ip=None) -> None:
    """Thread 0 stores `(slot + 1) mod SLOTS` at `addr` (a CTA's slot counter)."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(slot, loc, ip), _v(tidx, loc, ip)],
        "{\n.reg .pred p, q;\n.reg .b32 n;\n"
        f"add.s32 n, $1, 1;\nsetp.ge.s32 q, n, {SLOTS};\n@q mov.b32 n, 0;\n"
        "setp.eq.s32 p, $2, 0;\n@p st.volatile.global.b32 [$0], n;\n}\n",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _ld_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_volatile(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _poll3(a0: Int64, a1: Int64, a2: Int64, *, loc=None, ip=None):
    """Spin until the three 16-byte vectors at a0 / a1 / a2 hold no marker (the high bf16 lane
    of every 32-bit word is checked: 32-bit stores are single-copy atomic and a published lane
    is never -0.0); trap after `_SPIN_LIMIT` spins. Returns the 12 words."""
    lbl = "LAMPORT_TP_SUM_POLL3"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(12, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 12 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 12, Int32, T.i32(), loc, ip)


@dsl_user_op
def _unpack_bf16x2(word: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(2, T.f32()),
        [_v(word, loc, ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xFFFF0000;\nmov.b32 $1, t;\n}\n",
        "=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 2, Float32, T.f32(), loc, ip)


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(lo, loc, ip), _v(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sanitize(word: Int32, *, loc=None, ip=None) -> Int32:
    """Each bf16 -0.0 lane of `word` as +0.0."""
    return Int32(
        _asm(
            T.i32(),
            [_v(word, loc, ip)],
            "{\n.reg .b32 t;\n.reg .pred p, q;\n"
            "and.b32 t, $1, 0xFFFF;\nsetp.eq.u32 p, t, 0x8000;\n"
            "and.b32 t, $1, 0xFFFF0000;\nsetp.eq.u32 q, t, 0x80000000;\n"
            "mov.b32 $0, $1;\n@p and.b32 $0, $0, 0xFFFF0000;\n@q and.b32 $0, $0, 0xFFFF;\n}\n",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(a, loc, ip), _v(b, loc, ip)], "add.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


# ---------------------------------------------------------------------------- trace time ---
def _offset(k, slot, src_rank: int, row, col):
    """Byte offset of (slot, source rank, row, col) inside one rank's slot buffer."""
    return (
        (Int64(slot) * Int64(k.world) + Int64(src_rank)) * Int64(k.buf_rows * k.hidden * 2)
        + Int64(row) * Int64(k.hidden * 2)
        + Int64(col) * Int64(2)
    )


def _plain_partial(x, x_row_bytes, row, col):
    """This rank's vector (4 words = 8 bf16 lanes) of (row, col..col+7), -0.0 lanes as +0.0."""
    w = _ld_v4(x + Int64(row) * x_row_bytes + Int64(col) * Int64(2))
    return [_sanitize(w[j]) for j in range(4)]


def _publish(k, local, bufs, slot, row, col):
    off = _offset(k, slot, k.rank, row, col)
    for p in range(k.world):
        if p != k.rank:
            _st_v4_volatile(bufs[p] + off, local[0], local[1], local[2], local[3])


def _reduce_store_clean(k, local, bufs, slot, row, col, out):
    """Wait for the peers' vectors, sum in rank order in fp32, round once, store, and write
    the marker back into the peers' vectors (this thread is their one reader)."""
    peers = [p for p in range(k.world) if p != k.rank]
    addrs = [bufs[k.rank] + _offset(k, slot, p, row, col) for p in peers]
    got = _poll3(*addrs)
    words = {k.rank: list(local)}
    for i, p in enumerate(peers):
        words[p] = [got[4 * i + j] for j in range(4)]
    red = [Float32(0.0)] * 8
    for r in range(k.world):
        for j in range(4):
            v_lo, v_hi = _unpack_bf16x2(words[r][j])
            red[2 * j] = _add(red[2 * j], v_lo)
            red[2 * j + 1] = _add(red[2 * j + 1], v_hi)
    o = [_pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]
    s = Int32(_SENTINEL_WORD)
    for a in addrs:
        _st_v4_volatile(a, s, s, s, s)
    _st_v4(out + Int64(row) * Int64(k.hidden * 2) + Int64(col) * Int64(2), o[0], o[1], o[2], o[3])


class _Kernel:
    """Compile-time shape of one launch: the rank, the hidden width, the slot buffer's rows and
    PDL with its release point."""

    def __init__(self, rank: int, hidden: int, buf_rows: int, use_pdl: bool, early: bool):
        assert hidden % CHUNK == 0 and 0 <= rank < WORLD, (hidden, rank)
        self.rank = int(rank)
        self.world = WORLD
        self.hidden = int(hidden)
        self.chunk = CHUNK
        self.threads = CHUNK // 8
        self.buf_rows = int(buf_rows)
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        x_row_bytes: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        counters: Int64,
        state: cute.Tensor,
        num_rows: Int32,
        stream: CUstream,
    ):
        # `state` (an unused int32 tensor) lets the TVM-FFI launcher bind the caller's stream.
        self.kernel(x, x_row_bytes, out, b0, b1, b2, b3, counters, state).launch(
            grid=[self.hidden // self.chunk, num_rows, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        x_row_bytes: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        counters: Int64,
        state_tensor: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        bufs = [b0, b1, b2, b3]
        counter = counters + Int64(row * Int32(self.hidden // self.chunk) + cta) * Int64(4)
        slot = _ld_b32_volatile(counter)
        local = _plain_partial(x, x_row_bytes, row, col)
        _publish(self, local, bufs, slot, row, col)
        if cutlass.const_expr(self.use_pdl and not self.early):
            cute.arch.griddepcontrol_launch_dependents()
        _reduce_store_clean(self, local, bufs, slot, row, col, out)
        cute.arch.sync_threads()
        _st_next_slot(counter, slot, tidx)


#: Compiled launches by (rank, hidden, buf_rows, use_pdl, early); read by the tests to show that
#: nothing compiles after the build.
_COMPILED: dict = {}


def _compile(rank: int, hidden: int, buf_rows: int, use_pdl: bool, early: bool):
    """The compiled launch of one shape, once a process (at `build`, before any capture)."""
    key = (int(rank), int(hidden), int(buf_rows), bool(use_pdl), bool(use_pdl) and bool(early))
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        kern = _Kernel(rank, hidden, buf_rows, use_pdl, early)
        z64, z32 = Int64(0), Int32(0)
        state_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64, z64, z64, z64, z64, z64, z64, z64, state_fake, z32,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _COMPILED[key] = fn
    return fn


@dataclass
class LamportTpSum:
    """One rank's slot buffers (kept mapped by `ipc`), its slot counters and compiled launch."""

    rank: int
    hidden: int
    max_rows: int
    ipc: object
    peers: tuple
    counters: torch.Tensor
    state: torch.Tensor
    fn: object

    def takes(self, x: torch.Tensor) -> bool:
        """Whether the launch takes `x`; host facts every rank of the group shares."""
        return (
            x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= self.max_rows
            and x.shape[1] == self.hidden
            and x.stride(1) == 1
            and (x.stride(0) * 2) % 16 == 0
            and x.data_ptr() % 16 == 0
        )

    @property
    def workspace_bytes(self) -> int:
        return SLOTS * WORLD * self.max_rows * self.hidden * 2


def _launch(x: torch.Tensor, lam: LamportTpSum) -> torch.Tensor:
    rows = int(x.shape[0])
    out = torch.empty((rows, lam.hidden), dtype=torch.bfloat16, device=x.device)
    lam.fn(
        x.data_ptr(),
        x.stride(0) * 2,
        out.data_ptr(),
        *lam.peers,
        lam.counters.data_ptr(),
        lam.state,
        rows,
    )
    return out


def build(mapping, hidden: int, use_pdl: bool, early: bool = True) -> LamportTpSum:
    """Compile this rank's launch and open the group's slot buffers over `mapping`'s TP group
    (4 ranks, CUDA IPC, one node). A TP collective: every rank calls it at the same point, before
    any CUDA graph capture. A failure on any rank raises on every rank, with no rank left waiting
    in a later collective."""
    from tensorrt_llm._ipc_utils import IpcMemory, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed

    rank, world = mapping.tp_rank, mapping.tp_size
    assert world == WORLD, f"the launch sums over {WORLD} ranks, not {world}"
    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    rows = max_rows(hidden, sms)
    fn, err = None, None
    try:
        if rows < 1:
            raise ValueError(f"hidden {hidden} on {sms} SMs: no row count fits one CTA an SM")
        fn = _compile(rank, hidden, rows, use_pdl, early)
    except Exception as exc:  # noqa: BLE001 - every rank learns it before the next collective
        err = f"{type(exc).__name__}: {exc}"
    votes = dist.tp_allgather((int(hidden), rows, int(sms), err))
    bad = [(r, v) for r, v in enumerate(votes) if v[3] is not None or v[:3] != votes[0][:3]]
    if bad:
        raise RuntimeError(f"lamport tp_sum build: ranks disagree or failed: {bad}")
    nbytes = SLOTS * WORLD * rows * hidden * 2
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label="lamport tp_sum slots")
    init_err, counters, state, peers = None, None, None, ()
    try:
        assert ipc.open_ipc, "the TP group spans nodes: no CUDA IPC"
        (status,) = cuda.cuMemsetD32(ipc.local_ptr, _SENTINEL_U32, nbytes // 4)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of the lamport tp_sum slots: {status!r}")
        counters = torch.zeros((rows, hidden // CHUNK), dtype=torch.int32, device=dev)
        state = torch.zeros(4, dtype=torch.int32, device=dev)
        peers = tuple(int(p) for p in ipc.peer_ptrs)
        assert all(p % 16 == 0 for p in peers), peers
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate failure before any rank falls back
        init_err = f"{type(exc).__name__}: {exc}"
    # Barrier + collective error agreement so every rank's slots hold the marker before any publish.
    init_errs = dist.tp_allgather(init_err)
    bad_init = [(r, e) for r, e in enumerate(init_errs) if e is not None]
    if bad_init:
        raise RuntimeError(f"lamport tp_sum init failed: {bad_init}")
    return LamportTpSum(rank, int(hidden), rows, ipc, peers, counters, state, fn)


def reference(inputs_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
    """The sum every rank gets: each rank's bf16 partial (-0.0 as +0.0) summed in fp32 in rank
    order from +0.0, rounded once."""
    acc = torch.zeros_like(inputs_in_rank_order[0], dtype=torch.float32)
    for p in inputs_in_rank_order:
        acc = acc + torch.where(p.view(torch.int16) == _NEG_ZERO_BF16_I16, 0.0, p.float())
    return acc.to(torch.bfloat16)


def check_partial(rows: int, hidden: int, rank: int, seed: int, device) -> torch.Tensor:
    """A partial that drives every lane class: normal values over several magnitudes, -0.0 on
    this rank only, -0.0 on every rank (the marker's value: +0.0 out), subnormals, lanes that
    cancel exactly across the ranks and large values. Every rank can rebuild every rank's."""
    gen = torch.Generator(device=device).manual_seed(seed * 7919 + rank + 1)
    x = torch.randn(rows, hidden, generator=gen, device=device)
    x *= torch.exp2(torch.randint(-12, 9, (rows, hidden), generator=gen, device=device).float())
    x[:, rank::37] = -0.0
    x[:, 5::97] = -0.0
    x[:, 11::89] = (2.0**-130) * (rank + 1) * (1 - 2 * (rank % 2))
    sign = 1.0 if rank % 2 == 0 else -1.0
    x[:, 17::83] = sign * (1.0 + 2.0 ** -(rank // 2 + 3))
    x[:, 23::79] = 3.0e38 / 8
    return x.to(torch.bfloat16)


def self_check(lam: LamportTpSum, stock, mapping, seed: int = 4242) -> dict:
    """Compare the launch with `stock` (the sum it replaces) on every row count it serves and
    with `reference` over the gathered partials at a few; a TP collective. Returns this rank's
    differing lanes per row count, `{"stock": [...], "reference": [...]}`."""
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    vs_stock, vs_reference = [], []
    gathered_rows = sorted({1, 4, min(16, lam.max_rows), lam.max_rows})
    for rows in range(1, lam.max_rows + 1):
        x = check_partial(rows, lam.hidden, lam.rank, seed + rows, dev)
        got = _launch(x, lam)
        want = stock(x)
        vs_stock.append(int((got.view(torch.int16) != want.view(torch.int16)).sum()))
        if rows in gathered_rows:
            parts = [p.to(dev) for p in dist.tp_allgather(x.cpu())]
            ref = reference(parts)
            vs_reference.append(int((got.view(torch.int16) != ref.view(torch.int16)).sum()))
    torch.cuda.synchronize(dev)
    return {"stock": vs_stock, "reference": vs_reference, "reference_rows": gathered_rows}


class LamportTpSumOp(OpWrapper):
    """`out = lamport_tp_sum(x, lam)`: `x` (`[rows, hidden]` bf16, row-major, 16-byte aligned
    rows, `rows <= lam.max_rows`) summed over `lam`'s 4-rank TP group (`build`); returns a fresh
    tensor, the same on every rank and bitwise the MNNVL one-shot all-reduce's. Every rank calls
    it at the same point with the same rows."""

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(world=WORLD, hidden=hidden, rows=rows))
        for hidden, rows, why in (
            (2048, 1, "Qwen4-35B-A3B tp4: a draft decode step of one request"),
            (2048, 4, "Qwen4-35B-A3B tp4: an MTP-3 verify of one request (c1)"),
            (2048, 16, "Qwen4-35B-A3B tp4: an MTP-3 verify of four requests"),
            (2048, MAX_ROWS, "Qwen4-35B-A3B tp4: the launch's last row count"),
            (2560, 4, "Qwen3.8-Flash-Next tp4: an MTP-3 verify of one request"),
        )
    )

    note = """
    Source: one CuTe DSL kernel compiled per (rank, hidden) at `build` (`--enable-tvm-ffi`),
    over CUDA IPC buffers of the 4-rank TP group of one node; the plain sum of PR #23664's
    `tep_finalize_allreduce`, at any hidden width `CHUNK` divides and one regime. Certified on
    GB300 at the cells (bitwise the MNNVL one-shot op, eager and graph-replayed). Not certified:
    other world sizes, groups across nodes, a stream holding SMs that a launch's resident CTAs
    wait for.
    """

    def __call__(self, x: torch.Tensor, lam: LamportTpSum) -> torch.Tensor:
        return _launch(x, lam)

    def reference(self, inputs_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """Collective (the documented exception to mirroring `__call__`): every rank's `x` in
        rank order; the sum every rank gets."""
        return reference(inputs_in_rank_order)

    def is_valid(self, x: torch.Tensor, lam: LamportTpSum) -> None:
        assert lam.takes(x), (x.dtype, tuple(x.shape), tuple(x.stride()), lam.max_rows)


lamport_tp_sum = LamportTpSumOp()
