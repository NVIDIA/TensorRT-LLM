# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""indexer_topk_shard: the multicast all-gather of the selected top-k rows.

Each rank of the tensor-parallel group selects the rows of its own requests; this
exchange gives every rank every row. It is a Lamport all-gather over an MNNVL multicast
workspace owned by indexer_topk_shard (its own buffer, epoch and arrival counter, so its
calls never interleave with another collective's protocol state):

* the workspace holds three buffers of ``max_rows`` int32 rows of ``index_topk`` words
  followed by one 16-byte arrival flag per rank, every word ``0x80000000`` (never a top-k
  value: those are ``-1`` or a token position) until written;
* a call with epoch ``e`` stores the rank's rows and its arrival flag through the multicast
  address into buffer ``e % 3`` (rows at their row positions, one 16-byte store per four
  words), clears its own copy of buffer ``(e + 2) % 3`` (the previous call's rows and flags,
  all read by then), then every thread polls its 16-byte vectors (rows and the ranks' flags)
  of buffer ``e % 3`` in this rank's copy until no word is the sentinel and writes the rows
  to the output;
* the last CTA to arrive publishes the next epoch and the row count to clear next.

A rank that owns no rows still publishes its flag, so no rank leaves epoch ``e`` before
every rank entered it (and so finished epoch ``e - 1``, its clear included): ranks are at
most one epoch apart. A peer can write buffer ``(e + 2) % 3`` only at epoch ``e + 2``, after
it read this rank's epoch ``e + 1`` flag, which this rank stores in a later launch, after
this launch's clear. The grid never exceeds the SM count, so every CTA is resident (or becomes so as other
kernels finish) and the rank's own rows are always published: no rank waits on a CTA of
its own that cannot start. A poll that sees no data for ``timeout_ns`` traps: a peer that
never publishes is a dead rank, and the engine fails instead of serving rows it never
received.

The rows themselves are copied, never computed, so the gathered rows are bit-identical to
the owners' selections.
"""

import os
import platform
import threading
from typing import Callable, ClassVar, Dict, Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm.logger import logger

#: Every word of an unwritten Lamport slot.
SENTINEL = -2147483648  # 0x80000000
#: Threads per CTA of the exchange.
THREADS = 256
#: Largest tensor-parallel group of the exchange (one 16-byte arrival flag per rank).
MAX_WORLD = 8
FLAG_BYTES = 16 * MAX_WORLD
#: Upper bound of any legitimate cross-rank skew at the exchange (the first decode-shaped
#: forward compiles kernels rank by rank), below the executor's 300 s hang detector.
DEFAULT_TIMEOUT_S = 120.0
#: State words: epoch, rows of the previous call, arrivals, unused, completed calls.
STATE_EPOCH = 0
STATE_PREV_ROWS = 1
STATE_ARRIVALS = 2
STATE_CALLS = 4
STATE_WORDS = 8
# Polls between two deadline checks; the clock starts at the first check.
_POLLS_PER_CLOCK_CHECK = 1024


def _asm(res, operands, asm, constraints, loc, ip):
    return llvm.inline_asm(
        res,
        operands,
        asm,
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
def _poll_v4(addr: Int64, timeout_ns: Int64, *, loc=None, ip=None):
    """Spin until none of the four words at ``addr`` is the sentinel; return them.

    The ``%globaltimer`` deadline is checked every ``_POLLS_PER_CLOCK_CHECK`` polls and
    its clock starts at the first check, so a vector that arrives within that many polls
    never reads the timer. An expired deadline traps.
    """
    period = _POLLS_PER_CLOCK_CHECK
    checks = "".join(
        f"setp.eq.u32 p, ${w}, 0x80000000;\n@p bra IDX_SHARD_WAIT;\n" for w in range(4)
    )
    asm = (
        "{\n.reg .pred p;\n.reg .b32 n, t;\n.reg .b64 t0, now;\n"
        "mov.b32 n, 0;\nmov.b64 t0, 0;\n"
        "IDX_SHARD_POLL:\n"
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];\n" + checks + "bra IDX_SHARD_DONE;\n"
        "IDX_SHARD_WAIT:\n"
        f"add.u32 n, n, 1;\nand.b32 t, n, {period - 1};\nsetp.ne.u32 p, t, 0;\n"
        "@p bra IDX_SHARD_POLL;\n"
        "mov.u64 now, %globaltimer;\n"
        f"setp.eq.u32 p, n, {period};\n@p mov.b64 t0, now;\n"
        "sub.s64 now, now, t0;\nsetp.lt.s64 p, now, $5;\n@p bra IDX_SHARD_POLL;\n"
        "trap;\n"
        "IDX_SHARD_DONE:\n}\n"
    )
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip), _v(timeout_ns, loc, ip)],
        asm,
        "=r,=r,=r,=r,l,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _arrive(
    state: Int64,
    is_leader: Int32,
    num_ctas: Int32,
    num_rows: Int32,
    next_epoch: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Leader thread of each CTA counts in; the last CTA publishes the next epoch."""
    _asm(
        None,
        [
            _v(state, loc, ip),
            _v(is_leader, loc, ip),
            _v(num_ctas, loc, ip),
            _v(num_rows, loc, ip),
            _v(next_epoch, loc, ip),
        ],
        "{\n.reg .pred p, q;\n.reg .b32 old, c;\n"
        "setp.ne.s32 p, $1, 0;\nmov.b32 old, 0;\n"
        "@p atom.acq_rel.gpu.global.add.u32 old, [$0+8], 1;\n"
        "add.u32 c, old, 1;\nsetp.eq.u32 q, c, $2;\nand.pred q, q, p;\n"
        "@q st.global.u32 [$0+4], $3;\n@q st.global.u32 [$0+8], 0;\n"
        "@q red.relaxed.gpu.global.add.u32 [$0+16], 1;\n"
        "@q st.global.u32 [$0], $4;\n}\n",
        "l,r,r,r,r",
        loc,
        ip,
    )


class ShardExchangeKernel:
    """The all-gather for one row width, workspace capacity and launch policy."""

    def __init__(self, row_words: int, max_rows: int, use_pdl: bool):
        assert row_words % 4 == 0
        self.row_words = row_words
        self.max_rows = max_rows
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        src: Int64,
        dst: Int64,
        row_bytes: Int64,
        mc: Int64,
        uc: Int64,
        state: cute.Tensor,
        rank: Int32,
        world: Int32,
        own_lo: Int32,
        own_hi: Int32,
        num_rows: Int32,
        num_ctas: Int32,
        timeout_ns: Int64,
        stream: CUstream,
    ):
        # ``state`` is passed as a GPU tensor so the TVM-FFI launcher binds the caller's
        # current stream; every other buffer is a raw address.
        self.kernel(
            src,
            dst,
            row_bytes,
            mc,
            uc,
            state,
            rank,
            world,
            own_lo,
            own_hi,
            num_rows,
            num_ctas,
            timeout_ns,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        src: Int64,
        dst: Int64,
        row_bytes: Int64,
        mc: Int64,
        uc: Int64,
        state_tensor: cute.Tensor,
        rank: Int32,
        world: Int32,
        own_lo: Int32,
        own_hi: Int32,
        num_rows: Int32,
        num_ctas: Int32,
        timeout_ns: Int64,
    ):
        vecs_per_row = self.row_words // 4
        rows_bytes = self.max_rows * self.row_words * 4
        buffer_bytes = rows_bytes + FLAG_BYTES
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        state = Int64(state_tensor.iterator.toint())
        if cutlass.const_expr(self.use_pdl):
            # The rows are the previous kernel's output; the state is the previous call's.
            cute.arch.griddepcontrol_wait()
        epoch, prev_rows, _, _ = _ld_v4(state)
        cur = epoch % Int32(3)
        dirty = (epoch + Int32(2)) % Int32(3)
        total_threads = num_ctas * Int32(THREADS)
        gtid = cta * Int32(THREADS) + tidx

        # 1. Publish this rank's arrival flag and rows through the multicast address.
        cur_mc = mc + Int64(cur) * Int64(buffer_bytes)
        if gtid == Int32(0):
            zero = Int32(0)
            _st_v4(cur_mc + Int64(rows_bytes) + Int64(rank) * Int64(16), epoch, zero, zero, zero)
        own_vecs = (own_hi - own_lo) * Int32(vecs_per_row)
        for v in cutlass.range(gtid, own_vecs, total_threads):
            row = own_lo + v // Int32(vecs_per_row)
            col = v % Int32(vecs_per_row)
            w = _ld_v4(src + Int64(row) * row_bytes + Int64(col) * Int64(16))
            vec = Int64(row) * Int64(vecs_per_row) + Int64(col)
            _st_v4(cur_mc + vec * Int64(16), w[0], w[1], w[2], w[3])

        # 2. Clear this rank's copy of the previous call's rows and flags.
        sentinel = Int32(SENTINEL)
        dirty_uc = uc + Int64(dirty) * Int64(buffer_bytes)
        for v in cutlass.range(gtid, prev_rows * Int32(vecs_per_row), total_threads):
            _st_v4(dirty_uc + Int64(v) * Int64(16), sentinel, sentinel, sentinel, sentinel)
        if gtid < Int32(MAX_WORLD):
            _st_v4(
                dirty_uc + Int64(rows_bytes) + Int64(gtid) * Int64(16),
                sentinel,
                sentinel,
                sentinel,
                sentinel,
            )

        # 3. Poll every rank's flag and every row in this rank's copy; write the rows out.
        cur_uc = uc + Int64(cur) * Int64(buffer_bytes)
        if gtid < world:
            _poll_v4(cur_uc + Int64(rows_bytes) + Int64(gtid) * Int64(16), timeout_ns)
        for v in cutlass.range(gtid, num_rows * Int32(vecs_per_row), total_threads):
            row = v // Int32(vecs_per_row)
            col = v % Int32(vecs_per_row)
            w = _poll_v4(cur_uc + Int64(v) * Int64(16), timeout_ns)
            _st_v4(dst + Int64(row) * row_bytes + Int64(col) * Int64(16), w[0], w[1], w[2], w[3])

        # 4. Arrival; the last CTA publishes the next epoch. Dependents launch only after it,
        # so even a dependent that does not wait for this grid never sees a stale epoch.
        cute.arch.sync_threads()
        _arrive(
            state,
            Int32(tidx == Int32(0)),
            num_ctas,
            num_rows,
            (epoch + Int32(1)) % Int32(3),
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


_COMPILED: Dict[Tuple, object] = {}


def compiled_exchange(row_words: int, max_rows: int, use_pdl: bool):
    """Return the compiled exchange for one shape, compiling it on first use (no GPU work)."""
    key = (row_words, max_rows, use_pdl)
    compiled = _COMPILED.get(key)
    if compiled is None:
        from cutlass.cute import runtime as cute_runtime

        kernel = ShardExchangeKernel(row_words, max_rows, use_pdl)
        zero64, zero32 = Int64(0), Int32(0)
        state_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (STATE_WORDS,), stride_order=(0,), assumed_align=16
        )
        compiled = cute.compile(
            kernel,
            zero64,
            zero64,
            zero64,
            zero64,
            zero64,
            state_fake,
            zero32,
            zero32,
            zero32,
            zero32,
            zero32,
            zero32,
            zero64,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _COMPILED[key] = compiled
    return compiled


def _default_use_pdl() -> bool:
    return (
        os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
    )


class ShardExchangeWorkspace:
    """Multicast Lamport buffers and local state of the all-gather for one TP group.

    Attributes:
        mc: int32 ``[3 * (max_rows * row_words + FLAG_BYTES / 4)]`` multicast view.
        uc: int32 view of the same region through this rank's unicast address.
        state: int32 ``[STATE_WORDS]`` local state (epoch, previous rows, arrivals, calls).
        rank: Rank in the tensor-parallel group.
        world: Ranks of the group.
    """

    _instances: ClassVar[Dict[Tuple, "ShardExchangeWorkspace"]] = {}
    _failed: ClassVar[Dict[Tuple, str]] = {}
    _lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, mapping, row_words: int, max_rows: int, use_pdl: bool, comm):
        from tensorrt_llm._torch.distributed.ops import (
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
        )

        self.mapping = mapping
        self.row_words = row_words
        self.max_rows = max_rows
        self.use_pdl = use_pdl
        self.rank = mapping.tp_rank
        self.world = mapping.tp_size
        self.comm = comm
        self.timeout_ns = int(DEFAULT_TIMEOUT_S * 1e9)
        if self.world > MAX_WORLD:
            raise ValueError(f"tensor-parallel size {self.world} > {MAX_WORLD}")
        words = 3 * (max_rows * row_words + FLAG_BYTES // 4)
        use_fabric = os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1" or mapping.is_multi_node()
        self.handle = _make_mnnvl_mcast_buffer(comm, words * 4, mapping, use_fabric)
        self.uc = self.handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int32, 0)
        self.mc = self.handle.get_mc_buffer((words,), torch.int32, 0)
        device = torch.device("cuda", _mnnvl_device_index(mapping))
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.state = torch.zeros((STATE_WORDS,), dtype=torch.int32, device=device)
        for name in ("uc", "mc", "state"):
            if getattr(self, name).data_ptr() % 16:
                raise RuntimeError(f"indexer_topk_shard buffer {name} is not 16-byte aligned")
        with torch.inference_mode():
            self.uc.fill_(SENTINEL)
            self.state.zero_()
        torch.cuda.synchronize()

    @staticmethod
    def _key(mapping, row_words: int, max_rows: int) -> Tuple:
        return (
            mapping.world_size,
            mapping.rank,
            mapping.tp_size,
            mapping.pp_size,
            mapping.cp_size,
            row_words,
            max_rows,
        )

    @classmethod
    def failure_reason(cls, mapping, row_words: int, max_rows: int) -> Optional[str]:
        """Why this group's workspace could not be created, or None."""
        return cls._failed.get(cls._key(mapping, row_words, max_rows))

    @classmethod
    def get_or_create(
        cls,
        mapping,
        row_words: int,
        max_rows: int,
        local_reason: str = "",
        prepare: Optional[Callable[[], None]] = None,
    ) -> Optional["ShardExchangeWorkspace"]:
        """Return the group's workspace, creating it collectively on first use.

        Every rank of the tensor-parallel group must reach this in the same order (it is
        called from the same layer of the same forward on every rank). The ranks agree on
        the capability (``local_reason`` plus the exchange compile and the platform), then
        allocate and agree on success; a failure on any rank keeps every rank on the
        unsharded path. ``prepare`` (the caller's kernel compiles) runs on every rank before
        the agreement, so no rank later waits in an exchange while a peer compiles; an
        exception in it is a local failure every rank agrees on. Returns None during
        CUDA-graph capture when the workspace was not created before.
        """
        key = cls._key(mapping, row_words, max_rows)
        ws = cls._instances.get(key)
        if ws is not None or key in cls._failed:
            return ws
        if torch.cuda.is_current_stream_capturing():
            return None
        with cls._lock:
            if key in cls._instances or key in cls._failed:
                return cls._instances.get(key)
            ws, reason = cls._create(mapping, row_words, max_rows, local_reason, prepare)
            if ws is None:
                cls._failed[key] = reason
                logger.info(f"[glm_moe_dsa] indexer_topk_shard/workspace: not created ({reason})")
            else:
                cls._instances[key] = ws
                logger.info(
                    f"[glm_moe_dsa] indexer_topk_shard/workspace: created "
                    f"({ws.uc.numel() * 4} bytes, rank {ws.rank}/{ws.world}, pdl {ws.use_pdl})"
                )
            return ws

    @classmethod
    def _create(
        cls,
        mapping,
        row_words: int,
        max_rows: int,
        local_reason: str,
        prepare: Optional[Callable[[], None]] = None,
    ) -> Tuple[Optional["ShardExchangeWorkspace"], str]:
        from tensorrt_llm._torch.distributed.ops import _mnnvl_workspace_all_succeeded
        from tensorrt_llm._utils import mpi_disabled

        from ..post_moe_hop.workspace import PostMoeHopWorkspace

        if mpi_disabled():
            # Without MPI every rank takes this branch before any collective.
            return None, "MPI is disabled"
        # The TP-group communicator the post-MoE hop splits once per mapping.
        comm = PostMoeHopWorkspace.comm_for(mapping)
        use_pdl = _default_use_pdl()
        if not local_reason:
            local_reason = _local_capability_reason(row_words, max_rows, use_pdl)
        if not local_reason and prepare is not None:
            try:
                prepare()
            except Exception as exc:  # noqa: BLE001 - agreed across ranks below
                local_reason = f"preparation failed ({type(exc).__name__}: {exc})"
        if not _mnnvl_workspace_all_succeeded(comm, not local_reason):
            return None, local_reason or "another rank is not capable"
        ws: Optional[ShardExchangeWorkspace] = None
        error: Optional[Exception] = None
        try:
            ws = cls(mapping, row_words, max_rows, use_pdl, comm)
        except Exception as exc:  # noqa: BLE001 - converged across ranks below
            error = exc
        # Also fences the initialization: no rank publishes before every rank cleared its
        # buffers.
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            return None, f"workspace allocation failed on a rank ({error!r})"
        return ws, ""

    def calls(self) -> int:
        """Completed exchanges on this rank (synchronizes the device)."""
        torch.cuda.synchronize(self.state.device)
        return int(self.state[STATE_CALLS].item())

    def all_gather_rows(
        self, rows: torch.Tensor, own_lo: int, own_hi: int, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Give every rank every row: rows ``[own_lo, own_hi)`` of ``rows`` are this rank's.

        Args:
            rows: ``[R, row_words]`` int32, 16-byte aligned rows (row stride a multiple of
                four words); only this rank's rows are read.
            own_lo: First row of this rank.
            own_hi: One past the last row of this rank (``own_lo`` when it owns none).
            out: ``[R, row_words]`` int32 output with ``rows``'s strides; None writes
                ``rows`` in place.

        Returns:
            ``out`` (or ``rows``) holding every rank's rows.
        """
        out = rows if out is None else out
        num_rows = rows.shape[0]
        if num_rows > self.max_rows or rows.shape[1] != self.row_words:
            raise ValueError(
                f"rows {tuple(rows.shape)} outside the workspace "
                f"[{self.max_rows}, {self.row_words}]"
            )
        if out.shape != rows.shape or out.stride() != rows.stride():
            raise ValueError("out must have the shape and strides of rows")
        if not 0 <= own_lo <= own_hi <= num_rows:
            raise ValueError(f"own rows [{own_lo}, {own_hi}) outside {num_rows}")
        if rows.dtype != torch.int32 or rows.stride(1) != 1 or rows.stride(0) % 4:
            raise ValueError("rows must be int32 with a row stride of whole 16-byte vectors")
        if rows.data_ptr() % 16 or out.data_ptr() % 16:
            raise ValueError("rows and out must be 16-byte aligned")
        vecs = num_rows * (self.row_words // 4)
        num_ctas = max(1, min(-(-vecs // THREADS), self.num_sms))
        compiled = compiled_exchange(self.row_words, self.max_rows, self.use_pdl)
        compiled(
            rows.data_ptr(),
            out.data_ptr(),
            rows.stride(0) * 4,
            self.mc.data_ptr(),
            self.uc.data_ptr(),
            self.state,
            self.rank,
            self.world,
            own_lo,
            own_hi,
            num_rows,
            num_ctas,
            self.timeout_ns,
        )
        return out


def _local_capability_reason(row_words: int, max_rows: int, use_pdl: bool) -> str:
    """This rank's platform and compile check ("" when capable)."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if "aarch64" not in platform.machine().lower() and os.environ.get("TLLM_TEST_MNNVL") != "1":
        return "MNNVL multicast workspace requires an aarch64 NVLink domain"
    try:
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    except ImportError as exc:
        return f"import failed: {exc}"
    if not MnnvlMemory.supports_mnnvl() and os.environ.get("TLLM_TEST_MNNVL") != "1":
        return "MNNVL not supported on this device"
    try:
        compiled_exchange(row_words, max_rows, use_pdl)
    except Exception as exc:  # noqa: BLE001 - agreed across ranks by the caller
        return f"exchange compile failed ({type(exc).__name__}: {exc})"
    return ""
